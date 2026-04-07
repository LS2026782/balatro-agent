"""OCR for extracting numerical values from the game UI.

Uses a pluggable ``OCRBackend`` (ONNX Runtime preferred, PaddleOCR as
fallback).  The key optimisation is ``read_regions_batch()``, which
crops all requested regions from a frame and passes the batch to the
backend in a **single** inference call — eliminating the overhead of
spinning up the engine once per region per frame.

Individual ``read_number()`` / ``read_text()`` methods are preserved
for backward compatibility but delegate to the backend as well.

Includes image preprocessing (grayscale conversion, contrast
enhancement, thresholding) used only for the legacy ``preprocess_for_ocr``
public helper; the backends handle their own input normalisation.
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from balatro.vision.ocr_backend import OCRBackend, create_backend
from balatro.vision.regions import (
    BASE_HEIGHT,
    BASE_WIDTH,
    REGIONS,
    ScreenRegion,
    scale_regions,
)


def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """Preprocess a BGR crop for OCR.

    Pipeline: grayscale → CLAHE contrast → Otsu threshold → invert
    (white text on black background → black text on white for OCR).
    """
    if image.size == 0:
        return image

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    _, thresh = cv2.threshold(
        enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    return thresh


def _parse_number_text(text: str) -> int | None:
    """Parse a raw OCR string into an integer.

    Handles comma separators (e.g. ``"1,234"``), dollar signs, and
    common OCR misreads.
    """
    cleaned = text.strip().replace(",", "").replace("$", "")
    cleaned = cleaned.replace("O", "0").replace("o", "0")
    cleaned = cleaned.replace("l", "1").replace("I", "1")
    digits = re.sub(r"[^0-9\-]", "", cleaned)
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


# Minimum crop dimension before 3× nearest-neighbour upscaling is
# applied — Balatro's pixel-art glyphs need to be large enough for
# the recognition model.
_UPSCALE_THRESHOLD: int = 300


def _prepare_crop(
    frame: np.ndarray,
    region: ScreenRegion,
) -> np.ndarray:
    """Crop a region from the frame and upscale if too small."""
    row_s, col_s = region.as_slice()
    cropped = frame[row_s, col_s]
    if cropped.size == 0:
        return cropped

    h, w = cropped.shape[:2]
    if max(h, w) < _UPSCALE_THRESHOLD:
        cropped = cv2.resize(
            cropped, None, fx=3, fy=3,
            interpolation=cv2.INTER_NEAREST,
        )
    return cropped


class BalatroOCR:
    """Extracts text and numbers from specific screen regions.

    Accepts an ``OCRBackend`` for pluggable inference.  When none is
    supplied, ``create_backend()`` auto-selects the best available
    runtime (ONNX → Paddle → unavailable stub).

    Parameters
    ----------
    backend:
        Pre-constructed backend instance.
    allow_fallback:
        Forwarded to ``create_backend()`` when *backend* is ``None``.
        When ``False`` (default), raises ``RuntimeError`` if no backend
        is available.
    """

    def __init__(
        self,
        backend: OCRBackend | None = None,
        *,
        allow_fallback: bool = False,
    ) -> None:
        self._backend: OCRBackend = backend or create_backend(
            allow_fallback=allow_fallback,
        )

    @property
    def is_available(self) -> bool:
        """Whether the underlying backend is ready for inference."""
        return self._backend.is_available

    # ---------------------------------------------------------------
    # Batch API (preferred — single inference call per frame)
    # ---------------------------------------------------------------

    def read_regions_batch(
        self,
        frame: np.ndarray,
        region_keys: list[str],
    ) -> dict[str, int | None]:
        """Batch-read integer values from multiple screen regions.

        All regions are cropped, upscaled if necessary, and passed to
        the backend in a **single** ``recognize_batch()`` call.

        Parameters
        ----------
        frame:
            Full-resolution BGR game frame.
        region_keys:
            Keys into the canonical ``REGIONS`` dictionary.

        Returns
        -------
        dict[str, int | None]
            Mapping of region key → parsed integer (or ``None``).
        """
        if frame.ndim < 2:
            return {k: None for k in region_keys}

        regions = self._resolve_regions(frame)
        crops = [_prepare_crop(frame, regions[k]) for k in region_keys]
        texts = self._backend.recognize_batch(crops)

        result: dict[str, int | None] = {}
        for key, text in zip(region_keys, texts):
            result[key] = _parse_number_text(text) if text else None
        return result

    # ---------------------------------------------------------------
    # Single-region API (backward compatible)
    # ---------------------------------------------------------------

    def read_text(
        self,
        frame: np.ndarray,
        region: ScreenRegion,
    ) -> str | None:
        """Run OCR on the crop defined by *region* and return raw text."""
        if frame.ndim < 2:
            return None
        crop = _prepare_crop(frame, region)
        if crop.size == 0:
            return None
        texts = self._backend.recognize_batch([crop])
        return texts[0]

    def read_number(
        self,
        frame: np.ndarray,
        region: ScreenRegion,
    ) -> int | None:
        """Extract an integer from a screen region."""
        text = self.read_text(frame, region)
        if text is None:
            return None
        return _parse_number_text(text)

    # ---------------------------------------------------------------
    # Convenience helpers (delegate to batch or single API)
    # ---------------------------------------------------------------

    def _region_for_frame(
        self, frame: np.ndarray, key: str,
    ) -> ScreenRegion:
        """Return the named region scaled to the frame's resolution."""
        return self._resolve_regions(frame)[key]

    def _resolve_regions(
        self, frame: np.ndarray,
    ) -> dict[str, ScreenRegion]:
        """Return the REGIONS dict scaled to the frame's dimensions."""
        h, w = frame.shape[:2]
        if w == BASE_WIDTH and h == BASE_HEIGHT:
            return REGIONS
        return scale_regions(w, h)

    def read_money(self, frame: np.ndarray) -> int | None:
        """Extract current money value from the money display region."""
        return self.read_number(frame, self._region_for_frame(frame, "money_display"))

    def read_score(self, frame: np.ndarray) -> int | None:
        """Extract current score from the score display region."""
        return self.read_number(frame, self._region_for_frame(frame, "score_display"))

    def read_blind_target(self, frame: np.ndarray) -> int | None:
        """Extract blind target score from the target display region."""
        return self.read_number(frame, self._region_for_frame(frame, "blind_target"))

    def read_ante(self, frame: np.ndarray) -> int | None:
        """Extract current ante from the ante display region.

        The region may contain "Ante N/M" or "N / M"; we want just N.
        """
        region = self._region_for_frame(frame, "ante_display")
        text = self.read_text(frame, region)
        if text is None:
            return None
        m = re.search(r"(\d+)\s*/\s*\d+", text)
        if m:
            return int(m.group(1))
        return _parse_number_text(text)

    def read_hands(self, frame: np.ndarray) -> int | None:
        """Extract hands remaining from the hands display region."""
        return self.read_number(frame, self._region_for_frame(frame, "hands_remaining"))

    def read_discards(self, frame: np.ndarray) -> int | None:
        """Extract discards remaining from the discards display region."""
        return self.read_number(frame, self._region_for_frame(frame, "discards_remaining"))
