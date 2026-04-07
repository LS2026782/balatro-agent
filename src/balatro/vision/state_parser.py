"""Translates vision pipeline output into observation tensors.

Combines ``BalatroDetector``, ``BalatroOCR``, and ``TemplateMatcher``
outputs into the observation-dict format that matches the Gymnasium
environment's observation space.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from balatro.vision.detector import BalatroDetector, Detection
from balatro.vision.ocr import BalatroOCR
from balatro.vision.regions import BASE_HEIGHT, BASE_WIDTH, REGIONS, ScreenRegion, scale_regions
from balatro.vision.template_matcher import TemplateMatcher

OBSERVATION_KEYS: list[str] = [
    "hand",
    "jokers",
    "consumables",
    "deck_composition",
    "status",
    "boss_blind",
    "hand_levels",
    "vouchers",
    "shop",
    "deck_type_encoding",
]


class VisionStateParser:
    """Combines detection, OCR, and template matching into a full state observation."""

    def __init__(
        self,
        detector: BalatroDetector | None = None,
        ocr: BalatroOCR | None = None,
        template_matcher: TemplateMatcher | None = None,
        *,
        allow_fallback: bool = False,
    ) -> None:
        self.detector = detector or BalatroDetector(
            allow_fallback=allow_fallback,
        )
        self.ocr = ocr or BalatroOCR(allow_fallback=allow_fallback)
        self.template_matcher = template_matcher or TemplateMatcher()

    def _regions_for_frame(self, frame: np.ndarray) -> dict[str, ScreenRegion]:
        """Return REGIONS scaled to the actual frame dimensions."""
        h, w = frame.shape[:2]
        if w == BASE_WIDTH and h == BASE_HEIGHT:
            return REGIONS
        return scale_regions(w, h)

    _OCR_REGION_KEYS: list[str] = [
        "money_display",
        "score_display",
        "blind_target",
        "hands_remaining",
        "discards_remaining",
        "ante_display",
    ]

    def parse_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Parse a game frame into the observation-space format.

        Returns a dictionary whose keys match ``OBSERVATION_KEYS``.
        Values are numpy arrays for numeric fields and ``None`` for
        fields that could not be extracted from the frame.

        OCR regions are read in a **single batched** inference call
        via ``BalatroOCR.read_regions_batch()`` rather than invoking
        the engine once per region.
        """
        regions = self._regions_for_frame(frame)
        detections = self.detector.detect(frame)

        ocr_values = self.ocr.read_regions_batch(frame, self._OCR_REGION_KEYS)

        phase = self.template_matcher.detect_phase(frame)

        raw_state: dict[str, Any] = {
            "money": ocr_values.get("money_display"),
            "score": ocr_values.get("score_display"),
            "blind_target": ocr_values.get("blind_target"),
            "hands_remaining": ocr_values.get("hands_remaining"),
            "discards_remaining": ocr_values.get("discards_remaining"),
            "ante": ocr_values.get("ante_display"),
            "phase": phase,
            "detections": detections,
        }

        return self._build_observation(raw_state, regions)

    def _build_observation(
        self,
        raw: dict[str, Any],
        regions: dict[str, ScreenRegion] | None = None,
    ) -> dict[str, Any]:
        """Convert raw parsed values into the observation dict.

        Includes ``_detection_counts`` and ``_raw_detections`` metadata
        keys so downstream consumers (e.g. ``ActionDetector``) can work
        directly from YOLO output without needing OCR or templates.
        """
        from balatro.env.observation import (
            CONSUMABLE_OBS_SIZE,
            DECK_COMPOSITION_SIZE,
            HAND_OBS_SIZE,
            JOKER_OBS_SIZE,
            NUM_BOSS_BLINDS,
            NUM_DECK_TYPES,
            NUM_HAND_TYPES,
            NUM_VOUCHERS,
            SHOP_OBS_SIZE,
            STATUS_SIZE,
        )

        if regions is None:
            regions = REGIONS

        detections: list[Detection] = raw.get("detections", [])

        hand_cards = self._filter_detections(
            detections, "playing_card", regions["hand_area"],
        )
        joker_cards = self._filter_detections(
            detections, "joker_card", regions["joker_rack"],
        )

        # Count detections by class for action-detection use
        det_counts: dict[str, int] = {}
        for d in detections:
            det_counts[d.class_name] = det_counts.get(d.class_name, 0) + 1

        obs: dict[str, Any] = {
            "hand": np.zeros(HAND_OBS_SIZE, dtype=np.int8),
            "jokers": np.zeros(JOKER_OBS_SIZE, dtype=np.int8),
            "consumables": np.zeros(CONSUMABLE_OBS_SIZE, dtype=np.int8),
            "deck_composition": np.zeros(
                DECK_COMPOSITION_SIZE, dtype=np.float32,
            ),
            "status": self._encode_status(raw),
            "boss_blind": np.zeros(NUM_BOSS_BLINDS, dtype=np.int8),
            "hand_levels": np.full(
                NUM_HAND_TYPES, 1.0 / 20.0, dtype=np.float32,
            ),
            "vouchers": np.zeros(NUM_VOUCHERS, dtype=np.int8),
            "shop": np.zeros(SHOP_OBS_SIZE, dtype=np.int8),
            "deck_type_encoding": np.zeros(NUM_DECK_TYPES, dtype=np.int8),
            # Metadata for action detection (prefixed with _ to avoid
            # collision with observation-space keys)
            "_detection_counts": det_counts,
            "_hand_card_count": len(hand_cards),
            "_joker_count": len(joker_cards),
            "_total_detections": len(detections),
            "_raw_ocr": {
                "money": raw.get("money"),
                "score": raw.get("score"),
                "ante": raw.get("ante"),
                "hands_remaining": raw.get("hands_remaining"),
                "discards_remaining": raw.get("discards_remaining"),
            },
            "_phase": raw.get("phase"),
        }

        return obs

    def _encode_status(self, raw: dict[str, Any]) -> np.ndarray:
        """Build the 15-element status vector from raw OCR values."""
        from balatro.env.observation import STATUS_SIZE, _log_norm

        vec = np.zeros(STATUS_SIZE, dtype=np.float32)
        money = raw.get("money") or 0
        ante = raw.get("ante") or 1
        blind_target = raw.get("blind_target") or 0
        hands = raw.get("hands_remaining") or 0
        discards = raw.get("discards_remaining") or 0
        score = raw.get("score") or 0

        vec[0] = min(money / 200.0, 1.0)
        vec[1] = min(ante / 8.0, 1.0)
        vec[2] = _log_norm(blind_target)
        vec[3] = min(hands / 10.0, 1.0)
        vec[4] = min(discards / 8.0, 1.0)
        vec[5] = min(8.0 / 12.0, 1.0)  # default hand size
        vec[6] = _log_norm(score)
        vec[7] = min(5.0 / 20.0, 1.0)  # default interest cap

        phase = raw.get("phase")
        if phase == "blind_select":
            vec[12] = 1.0
        elif phase == "shop":
            vec[13] = 1.0
        elif phase == "hand":
            vec[14] = 1.0

        return vec

    @staticmethod
    def _filter_detections(
        detections: list[Detection],
        class_name: str,
        region: ScreenRegion,
    ) -> list[Detection]:
        """Return detections of *class_name* whose centre falls inside *region*."""
        filtered: list[Detection] = []
        rx, ry = region.x, region.y
        rr = region.x + region.width
        rb = region.y + region.height

        for d in detections:
            if d.class_name != class_name:
                continue
            cx = (d.bbox[0] + d.bbox[2]) // 2
            cy = (d.bbox[1] + d.bbox[3]) // 2
            if rx <= cx <= rr and ry <= cy <= rb:
                filtered.append(d)
        return filtered
