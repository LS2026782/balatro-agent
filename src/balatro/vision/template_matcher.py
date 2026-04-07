"""Template matching for static Balatro UI elements.

Uses OpenCV ``matchTemplate`` to locate buttons, phase indicators,
and boss blind icons by comparing against pre-saved template images.

Templates are loaded from a configurable directory.  When no templates
exist (initial development), all queries return ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from balatro.vision.regions import ScreenRegion


@dataclass
class MatchResult:
    """A single template match."""

    template_name: str
    confidence: float
    location: tuple[int, int]  # (x, y) of top-left corner
    size: tuple[int, int]      # (width, height) of the template


class TemplateMatcher:
    """Match pre-saved template images against game frames."""

    def __init__(self, template_dir: str = "data/templates") -> None:
        self._template_dir = Path(template_dir)
        self._templates: dict[str, np.ndarray] = {}
        self._load_templates()

    def _load_templates(self) -> None:
        """Load all PNG templates from the template directory."""
        if not self._template_dir.exists():
            return
        for path in self._template_dir.glob("*.png"):
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is not None:
                self._templates[path.stem] = img

    @property
    def template_count(self) -> int:
        """Number of loaded templates."""
        return len(self._templates)

    def match(
        self,
        frame: np.ndarray,
        template_name: str,
        threshold: float = 0.8,
        region: ScreenRegion | None = None,
    ) -> MatchResult | None:
        """Find *template_name* in *frame*.

        If *region* is provided, search is restricted to that sub-region.
        Returns ``None`` if no match exceeds *threshold*.
        """
        template = self._templates.get(template_name)
        if template is None:
            return None

        search_area = frame
        offset_x, offset_y = 0, 0
        if region is not None:
            row_s, col_s = region.as_slice()
            search_area = frame[row_s, col_s]
            offset_x = region.x
            offset_y = region.y

        if (
            search_area.shape[0] < template.shape[0]
            or search_area.shape[1] < template.shape[1]
        ):
            return None

        result = cv2.matchTemplate(
            search_area, template, cv2.TM_CCOEFF_NORMED,
        )
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val < threshold:
            return None

        h, w = template.shape[:2]
        return MatchResult(
            template_name=template_name,
            confidence=float(max_val),
            location=(max_loc[0] + offset_x, max_loc[1] + offset_y),
            size=(w, h),
        )

    def match_all(
        self,
        frame: np.ndarray,
        threshold: float = 0.8,
        region: ScreenRegion | None = None,
    ) -> list[MatchResult]:
        """Run all loaded templates against *frame*."""
        results: list[MatchResult] = []
        for name in self._templates:
            m = self.match(frame, name, threshold=threshold, region=region)
            if m is not None:
                results.append(m)
        return results

    def detect_phase(self, frame: np.ndarray) -> str | None:
        """Attempt to detect the current game phase via template matching.

        Looks for phase-indicator templates (``phase_blind_select``,
        ``phase_hand``, ``phase_shop``, ``phase_pack_open``).
        """
        phase_templates = [
            "phase_blind_select",
            "phase_hand",
            "phase_shop",
            "phase_pack_open",
        ]
        best: MatchResult | None = None
        for name in phase_templates:
            m = self.match(frame, name, threshold=0.7)
            if m is not None and (best is None or m.confidence > best.confidence):
                best = m

        if best is None:
            return None
        return best.template_name.replace("phase_", "")
