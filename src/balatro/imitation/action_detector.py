"""Detect what action the human took by comparing consecutive game states.

Compares vision-parsed observations from two consecutive frames and
infers the discrete action that was taken between them.

Primary detection uses YOLO detection counts (``_hand_card_count``,
``_joker_count``, ``_detection_counts``) which work even when OCR and
template matching are unavailable.  Falls back to OCR-derived status
values when available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class DetectedAction:
    """A detected human action between two game states."""

    action_type: str
    action_details: dict
    confidence: float
    action_index: Optional[int] = None


class ActionDetector:
    """Detects human actions by comparing consecutive vision states.

    Works with the ``_detection_counts``, ``_hand_card_count``, and
    ``_joker_count`` metadata fields populated by ``VisionStateParser``.
    """

    def detect_action(
        self,
        current_state: dict,
        previous_state: dict,
    ) -> Optional[DetectedAction]:
        """Compare two states and determine what action was taken."""
        current_phase = self._infer_phase(current_state)
        previous_phase = self._infer_phase(previous_state)

        if previous_phase != current_phase and previous_phase != "unknown":
            return self._detect_phase_transition(
                previous_state, current_state,
                previous_phase, current_phase,
            )

        if current_phase == "hand":
            return self._detect_hand_action(previous_state, current_state)
        if current_phase == "shop":
            return self._detect_shop_action(previous_state, current_state)
        if current_phase == "blind_select":
            return self._detect_blind_action(previous_state, current_state)
        if current_phase == "pack_open":
            return self._detect_pack_action()

        # Phase unknown — try detection-count-based heuristic
        return self._detect_from_counts(previous_state, current_state)

    # ------------------------------------------------------------------
    # Phase inference (works without templates or OCR)
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_phase(state: dict) -> str:
        """Infer game phase from detection patterns and metadata.

        Priority:
        1. Template-matcher result (``_phase`` key) if available.
        2. OCR-derived status vector flags (indices 12-14).
        3. Heuristic from YOLO detection class mix.
        """
        # 1. Template result
        template_phase = state.get("_phase")
        if template_phase is not None:
            return template_phase

        # 2. Status vector flags
        status = state.get("status", np.zeros(15))
        if hasattr(status, "tolist"):
            status = status.tolist()
        if len(status) >= 15:
            if status[12] > 0.5:
                return "blind_select"
            if status[13] > 0.5:
                return "shop"
            if status[14] > 0.5:
                return "hand"

        # 3. Heuristic from detection counts
        counts = state.get("_detection_counts", {})
        hand_cards = state.get("_hand_card_count", 0)
        total = state.get("_total_detections", 0)

        if total == 0:
            return "unknown"

        has_playing = hand_cards > 0
        has_booster = counts.get("booster_pack", 0) > 0
        has_voucher = counts.get("voucher", 0) > 0

        if has_booster or has_voucher:
            return "shop"
        if has_playing and hand_cards >= 3:
            return "hand"

        return "unknown"

    # ------------------------------------------------------------------
    # Phase-specific detectors
    # ------------------------------------------------------------------

    def _detect_hand_action(
        self, prev: dict, curr: dict,
    ) -> Optional[DetectedAction]:
        """Detect play or discard during hand phase."""
        prev_hand = self._get_hand_count(prev)
        curr_hand = self._get_hand_count(curr)
        prev_score = self._get_ocr_value(prev, "score") or 0
        curr_score = self._get_ocr_value(curr, "score") or 0

        cards_diff = prev_hand - curr_hand

        # Score increased — hand was played
        if curr_score > prev_score and prev_score > 0:
            return DetectedAction(
                action_type="play_hand",
                action_details={
                    "cards_played": max(cards_diff, 0),
                    "score_gained": curr_score - prev_score,
                },
                confidence=0.9,
            )

        # Hand card count dropped significantly (3+) — likely played
        if cards_diff >= 3:
            return DetectedAction(
                action_type="play_hand",
                action_details={"cards_played": cards_diff},
                confidence=0.8,
            )

        # Hand count dropped by 1-2 without score change — discard
        if 1 <= cards_diff <= 5 and curr_score == prev_score:
            return DetectedAction(
                action_type="discard",
                action_details={"cards_discarded": cards_diff},
                confidence=0.75,
            )

        return None

    def _detect_shop_action(
        self, prev: dict, curr: dict,
    ) -> Optional[DetectedAction]:
        """Detect buy, sell, reroll, or exit during shop phase."""
        prev_money = self._get_ocr_value(prev, "money") or 0
        curr_money = self._get_ocr_value(curr, "money") or 0
        prev_jokers = self._get_joker_count(prev)
        curr_jokers = self._get_joker_count(curr)

        if curr_jokers > prev_jokers:
            return DetectedAction(
                action_type="buy",
                action_details={
                    "item_type": "joker",
                    "cost": max(prev_money - curr_money, 0),
                },
                confidence=0.85,
            )

        if curr_jokers < prev_jokers and curr_money > prev_money:
            return DetectedAction(
                action_type="sell",
                action_details={
                    "item_type": "joker",
                    "money_gained": curr_money - prev_money,
                },
                confidence=0.85,
            )

        if curr_money < prev_money and prev_money > 0:
            cost = prev_money - curr_money
            if cost <= 5:
                return DetectedAction(
                    action_type="reroll",
                    action_details={"cost": cost},
                    confidence=0.7,
                )
            return DetectedAction(
                action_type="buy",
                action_details={"item_type": "unknown", "cost": cost},
                confidence=0.6,
            )

        return None

    def _detect_blind_action(
        self, prev: dict, curr: dict,
    ) -> Optional[DetectedAction]:
        """Detect play or skip blind."""
        return DetectedAction(
            action_type="play_blind",
            action_details={},
            confidence=0.7,
        )

    @staticmethod
    def _detect_pack_action() -> Optional[DetectedAction]:
        """Detect card selection from a pack."""
        return DetectedAction(
            action_type="select_pack",
            action_details={},
            confidence=0.6,
        )

    @staticmethod
    def _detect_phase_transition(
        prev: dict,
        curr: dict,
        prev_phase: str,
        curr_phase: str,
    ) -> Optional[DetectedAction]:
        """Handle phase transitions as action indicators."""
        if prev_phase == "blind_select" and curr_phase == "hand":
            return DetectedAction(
                action_type="play_blind", action_details={},
                confidence=0.9,
            )
        if prev_phase == "blind_select" and curr_phase == "shop":
            return DetectedAction(
                action_type="skip_blind", action_details={},
                confidence=0.9,
            )
        if prev_phase == "shop" and curr_phase == "blind_select":
            return DetectedAction(
                action_type="exit_shop", action_details={},
                confidence=0.9,
            )
        if prev_phase == "hand" and curr_phase == "shop":
            return DetectedAction(
                action_type="blind_defeated", action_details={},
                confidence=0.9,
            )
        if prev_phase == "hand" and curr_phase == "unknown":
            return DetectedAction(
                action_type="phase_change", action_details={},
                confidence=0.6,
            )
        return None

    # ------------------------------------------------------------------
    # Detection-count-based fallback (no OCR / no phase templates)
    # ------------------------------------------------------------------

    def _detect_from_counts(
        self, prev: dict, curr: dict,
    ) -> Optional[DetectedAction]:
        """Detect actions purely from YOLO detection count changes.

        Works even when OCR and template matching are unavailable.
        """
        prev_hand = self._get_hand_count(prev)
        curr_hand = self._get_hand_count(curr)
        prev_jokers = self._get_joker_count(prev)
        curr_jokers = self._get_joker_count(curr)
        prev_total = prev.get("_total_detections", 0)
        curr_total = curr.get("_total_detections", 0)

        hand_diff = prev_hand - curr_hand

        # Large drop in hand cards (3+) — hand was played
        if hand_diff >= 3:
            return DetectedAction(
                action_type="play_hand",
                action_details={
                    "cards_played": hand_diff,
                    "prev_hand": prev_hand,
                    "curr_hand": curr_hand,
                },
                confidence=0.75,
            )

        # Small drop in hand cards (1-2) — discard
        if 1 <= hand_diff <= 2 and prev_hand >= 3:
            return DetectedAction(
                action_type="discard",
                action_details={
                    "cards_discarded": hand_diff,
                    "prev_hand": prev_hand,
                    "curr_hand": curr_hand,
                },
                confidence=0.65,
            )

        # Joker count increased — bought a joker
        if curr_jokers > prev_jokers:
            return DetectedAction(
                action_type="buy",
                action_details={
                    "item_type": "joker",
                    "prev_jokers": prev_jokers,
                    "curr_jokers": curr_jokers,
                },
                confidence=0.7,
            )

        # Joker count decreased — sold a joker
        if curr_jokers < prev_jokers:
            return DetectedAction(
                action_type="sell",
                action_details={
                    "item_type": "joker",
                    "prev_jokers": prev_jokers,
                    "curr_jokers": curr_jokers,
                },
                confidence=0.7,
            )

        # Large change in total detections — scene transition
        if prev_total > 0 and curr_total > 0:
            ratio = curr_total / prev_total
            if ratio < 0.4 or ratio > 2.5:
                return DetectedAction(
                    action_type="scene_change",
                    action_details={
                        "prev_total": prev_total,
                        "curr_total": curr_total,
                    },
                    confidence=0.6,
                )

        return None

    # ------------------------------------------------------------------
    # State reading helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_hand_count(state: dict) -> int:
        """Get hand card count, preferring detection metadata."""
        count = state.get("_hand_card_count")
        if count is not None:
            return int(count)
        # Fallback: read from observation array
        hand = state.get("hand", np.array([]))
        if hasattr(hand, "reshape") and hand.size >= 36:
            hand = hand.reshape(-1, 36)
            return int(sum(1 for card in hand if card.sum() > 0))
        return 0

    @staticmethod
    def _get_joker_count(state: dict) -> int:
        """Get joker count, preferring detection metadata."""
        count = state.get("_joker_count")
        if count is not None:
            return int(count)
        # Fallback: read from observation array
        jokers = state.get("jokers", np.array([]))
        if hasattr(jokers, "reshape") and jokers.size >= 160:
            jokers = jokers.reshape(-1, 160)
            return int(sum(1 for j in jokers if j.sum() > 0))
        return 0

    @staticmethod
    def _get_ocr_value(state: dict, key: str) -> Optional[int]:
        """Get an OCR-derived value from state metadata."""
        raw_ocr = state.get("_raw_ocr", {})
        return raw_ocr.get(key)

    @staticmethod
    def _get_phase(state: dict) -> str:
        """Legacy helper — extract phase from status vector."""
        status = state.get("status", np.zeros(15))
        if hasattr(status, "tolist"):
            status = status.tolist()
        if len(status) >= 15:
            if status[12] > 0.5:
                return "hand"
            if status[13] > 0.5:
                return "shop"
            if status[14] > 0.5:
                return "blind_select"
        return "unknown"

    @staticmethod
    def _get_score(state: dict) -> float:
        """Extract current score from status vector."""
        status = state.get("status", np.zeros(15))
        if hasattr(status, "tolist"):
            status = status.tolist()
        if len(status) >= 7:
            return 10 ** (status[6] * 10)
        return 0.0

    @staticmethod
    def _get_money(state: dict) -> float:
        """Extract current money from status vector."""
        status = state.get("status", np.zeros(15))
        if hasattr(status, "tolist"):
            status = status.tolist()
        if len(status) >= 1:
            return status[0] * 200
        return 0.0
