"""YOLO-based entity detection for Balatro game elements.

Provides ``BalatroDetector`` which wraps an ``ultralytics.YOLO`` model
for detecting cards, Jokers, and UI elements in game frames.

By default, a missing or corrupt model file raises ``RuntimeError`` at
construction time to prevent silent training on empty observations.
Pass ``allow_fallback=True`` to revert to the legacy behaviour of
returning empty detection lists (useful for unit tests and CI
environments where model weights are unavailable).

See AUDIT_REMEDIATION_GUIDE.md § "Silent Failures and Fault Tolerance".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single object detected in a game frame."""

    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    class_id: int = 0


DETECTION_CLASSES: list[str] = [
    "playing_card",
    "joker_card",
    "booster_pack",
    "voucher",
    "tarot_card",
    "planet_card",
    "spectral_card",
    "ui_button",
]


class BalatroDetector:
    """Detects cards, Jokers, and UI elements in game frames.

    Parameters
    ----------
    model_path:
        Filesystem path to the YOLO ``.pt`` weights file.
    allow_fallback:
        When ``False`` (the default), a missing or unloadable model
        raises ``RuntimeError``.  Set to ``True`` for testing or CI
        environments where model weights are intentionally absent.
    """

    def __init__(
        self,
        model_path: str = "models/balatro_yolo.pt",
        *,
        allow_fallback: bool = False,
    ) -> None:
        self._model: Any = None
        self._model_path = model_path
        self._fallback = True
        self._allow_fallback = allow_fallback
        self._load_model()

    def _load_model(self) -> None:
        """Attempt to load the YOLO model.

        Raises ``RuntimeError`` when ``allow_fallback`` is ``False``
        and the model cannot be loaded.
        """
        path = Path(self._model_path)
        if not path.exists():
            msg = (
                f"YOLO model not found at {path}. "
                "Pass allow_fallback=True to suppress this error."
            )
            if not self._allow_fallback:
                raise RuntimeError(msg)
            logger.warning(msg + " Running in fallback mode.")
            self._fallback = True
            return

        try:
            from ultralytics import YOLO
            self._model = YOLO(str(path))
            self._fallback = False
        except Exception as exc:
            msg = (
                f"Failed to load YOLO model from {path}: {exc}. "
                "Pass allow_fallback=True to suppress this error."
            )
            if not self._allow_fallback:
                raise RuntimeError(msg) from exc
            logger.warning(msg + " Running in fallback mode.")
            self._fallback = True

    @property
    def is_fallback(self) -> bool:
        """Whether the detector is running without a trained model."""
        return self._fallback

    def detect(
        self,
        frame: np.ndarray,
        conf: float = 0.5,
    ) -> list[Detection]:
        """Run detection on a single frame.

        Returns an empty list in fallback mode.
        """
        if self._fallback or self._model is None:
            return []

        results = self._model(frame, conf=conf, verbose=False)
        return self._parse_results(results)

    def _parse_results(self, results: Any) -> list[Detection]:
        """Convert ultralytics results to ``Detection`` dataclasses."""
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                cls_name = (
                    result.names.get(cls_id, f"class_{cls_id}")
                    if hasattr(result, "names") else f"class_{cls_id}"
                )
                conf = float(boxes.conf[i].item())
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                detections.append(Detection(
                    class_name=cls_name,
                    confidence=conf,
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    class_id=cls_id,
                ))
        return detections
