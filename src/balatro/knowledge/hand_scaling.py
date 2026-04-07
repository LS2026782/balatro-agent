"""Precomputed scaling curves for hand types at various Planet levels.

Provides ``compute_hand_value_at_level`` which calculates the chips and
mult a hand type yields at a given Planet-card upgrade level, and
``RECOMMENDED_HAND_LEVELS`` mapping ante numbers to recommended
investment levels.
"""

from __future__ import annotations

from balatro.engine.constants import HAND_BASE_VALUES
from balatro.engine.models import HandType


def compute_hand_value_at_level(
    hand_type: HandType,
    level: int,
) -> tuple[int, int]:
    """Return ``(chips, mult)`` for *hand_type* at *level*.

    Level 1 is the base (no Planet upgrades).
    """
    base_chips, base_mult, chips_per_lvl, mult_per_lvl = (
        HAND_BASE_VALUES[hand_type.name]
    )
    chips = base_chips + (level - 1) * chips_per_lvl
    mult = base_mult + (level - 1) * mult_per_lvl
    return chips, mult


RECOMMENDED_HAND_LEVELS: dict[int, int] = {
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 6,
    6: 8,
    7: 10,
    8: 12,
}


def get_recommended_level(ante: int) -> int:
    """Return the recommended hand level for a given ante.

    Defaults to 12 for antes beyond 8.
    """
    return RECOMMENDED_HAND_LEVELS.get(ante, 12)
