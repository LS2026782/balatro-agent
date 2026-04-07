"""Shared vision utilities for bounding-box rendering and coordinate scaling.

Consolidates duplicated logic from ``scripts/preannotate.py``,
``scripts/debug_vision.py``, and ``scripts/_ocr_overlay.py`` into a
single, reusable module.

See AUDIT_REMEDIATION_GUIDE.md § "Consolidation of Operational Vision
Scripts".
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from balatro.vision.regions import (
    BASE_HEIGHT,
    BASE_WIDTH,
    REGIONS,
    ScreenRegion,
    scale_regions,
)

DEFAULT_COLORS: dict[str, tuple[int, int, int]] = {
    "playing_card": (0, 0, 255),
    "joker_card": (255, 0, 0),
    "booster_pack": (0, 255, 0),
    "voucher": (128, 0, 128),
    "tarot_card": (0, 165, 255),
    "planet_card": (255, 255, 0),
    "spectral_card": (255, 0, 255),
    "ui_button": (0, 255, 255),
}

OCR_REGION_COLORS: dict[str, tuple[int, int, int]] = {
    "score_display": (0, 255, 255),
    "money_display": (0, 255, 0),
    "blind_target": (255, 0, 255),
    "hands_remaining": (255, 128, 0),
    "discards_remaining": (0, 128, 255),
    "ante_display": (128, 255, 0),
}


def scale_coords(
    ref_w: int,
    ref_h: int,
    actual_w: int,
    actual_h: int,
) -> tuple[float, float]:
    """Return ``(sx, sy)`` scale factors from reference to actual resolution."""
    return actual_w / ref_w, actual_h / ref_h


def scale_box(
    box: tuple[int, int, int, int],
    sx: float,
    sy: float,
) -> tuple[int, int, int, int]:
    """Scale an ``(x1, y1, x2, y2)`` bounding box by ``(sx, sy)``."""
    return (
        int(box[0] * sx),
        int(box[1] * sy),
        int(box[2] * sx),
        int(box[3] * sy),
    )


def draw_bbox(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
    font_scale: float = 0.45,
) -> None:
    """Draw a labelled bounding box on *frame* in-place."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        frame, label, (x1, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1,
    )


def draw_detections(
    frame: np.ndarray,
    detections: Sequence[object],
    colors: dict[str, tuple[int, int, int]] | None = None,
    thickness: int = 2,
) -> np.ndarray:
    """Draw Detection objects on a copy of *frame* and return it.

    Each *detection* must have ``.class_name``, ``.confidence``, and
    ``.bbox`` attributes (matching ``balatro.vision.detector.Detection``).
    """
    if colors is None:
        colors = DEFAULT_COLORS
    annotated = frame.copy()
    for d in detections:
        color = colors.get(d.class_name, (255, 255, 255))  # type: ignore[attr-defined]
        label = f"{d.class_name} {d.confidence:.2f}"  # type: ignore[attr-defined]
        draw_bbox(annotated, d.bbox, label, color, thickness)  # type: ignore[attr-defined]
    return annotated


def draw_ocr_regions(
    frame: np.ndarray,
    region_names: Sequence[str] | None = None,
    colors: dict[str, tuple[int, int, int]] | None = None,
    thickness: int = 1,
    font_scale: float = 0.35,
) -> None:
    """Draw named OCR regions on *frame* in-place, auto-scaled."""
    if colors is None:
        colors = OCR_REGION_COLORS
    if region_names is None:
        region_names = list(colors.keys())

    h, w = frame.shape[:2]
    if (w, h) != (BASE_WIDTH, BASE_HEIGHT):
        regions = scale_regions(w, h)
    else:
        regions = REGIONS

    for name in region_names:
        if name not in regions:
            continue
        r = regions[name]
        col = colors.get(name, (255, 255, 255))
        cv2.rectangle(
            frame, (r.x, r.y), (r.x + r.width, r.y + r.height),
            col, thickness,
        )
        cv2.putText(
            frame, name, (r.x, r.y - 3),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, col, 1,
        )


def regions_for_frame(
    frame: np.ndarray,
) -> dict[str, ScreenRegion]:
    """Return the canonical REGIONS dict scaled to the frame's resolution."""
    h, w = frame.shape[:2]
    if w == BASE_WIDTH and h == BASE_HEIGHT:
        return REGIONS
    return scale_regions(w, h)
