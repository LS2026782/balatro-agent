"""Draw proposed OCR regions on a saved game frame and test OCR on them.

Uses a previously-captured debug frame that shows actual Balatro gameplay
so we can verify region alignment even when the game isn't in the foreground.
"""
import glob
import os
import sys

os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2

from balatro.vision.regions import ScreenRegion
from balatro.vision.vision_utils import draw_bbox, regions_for_frame

candidates = sorted(glob.glob("vision_data/screenshots/*.png"))
if candidates:
    src_path = candidates[-1]
else:
    src_path = "vision_data/debug/frame_3.png"

if len(sys.argv) > 1:
    src_path = sys.argv[1]

frame = cv2.imread(src_path)
if frame is None:
    sys.exit(f"Cannot read {src_path}")
print(f"Source: {src_path}  shape: {frame.shape}")

OLD = {
    "score_display":      (20, 395, 400, 90),
    "blind_target":       (280, 110, 135, 55),
    "money_display":      (260, 880, 155, 70),
    "hands_remaining":    (240, 710, 90, 110),
    "discards_remaining": (345, 710, 120, 110),
    "ante_display":       (245, 940, 110, 90),
}

COLORS_OLD = (0, 0, 255)
COLORS_NEW = (0, 255, 0)

scaled = regions_for_frame(frame)
SCALED = {
    k: (scaled[k].x, scaled[k].y, scaled[k].width, scaled[k].height)
    for k in OLD
}

out = frame.copy()

for name, (x, y, w, h) in OLD.items():
    cv2.rectangle(out, (x, y), (x + w, y + h), COLORS_OLD, 1)

for name, (x, y, w, h) in SCALED.items():
    draw_bbox(
        out,
        (x, y, x + w, y + h),
        name,
        color=COLORS_NEW,
        thickness=2,
        font_scale=0.35,
    )

os.makedirs("vision_data/debug", exist_ok=True)
cv2.imwrite("vision_data/debug/ocr_regions_overlay.png", out)
print("Saved: vision_data/debug/ocr_regions_overlay.png (red=old, green=new)")

print("\n--- Crop sizes ---")
for name, (x, y, w, h) in SCALED.items():
    crop = frame[y : y + h, x : x + w]
    cv2.imwrite(f"vision_data/debug/crop_{name}.png", crop)
    print(f"  {name:25s}  {w}x{h} saved to crop_{name}.png")

from balatro.vision.ocr import BalatroOCR

ocr = BalatroOCR(allow_fallback=True)
print(f"\nPaddleOCR available: {ocr.is_available}")

if ocr.is_available:
    print("\n--- OCR on scaled regions ---")
    for name, (x, y, w, h) in SCALED.items():
        region = ScreenRegion(x, y, w, h)
        text = ocr.read_text(frame, region)
        number = ocr.read_number(frame, region)
        print(f"  {name:25s}  text={text!r:20s}  number={number}")
