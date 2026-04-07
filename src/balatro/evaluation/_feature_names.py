"""Human-readable feature name generation for the flattened observation.

Maps each index in the flat observation vector to a descriptive name
such as ``"hand_card_0_rank_2"``, ``"joker_1_id_42"``, or ``"status_money"``.
The names follow alphabetical key order used by ``FlattenObservation``.
"""

from __future__ import annotations

from balatro.env.observation import (
    CARD_FEATURES,
    CONSUMABLE_FEATURES,
    CONSUMABLE_OBS_SIZE,
    DECK_COMPOSITION_SIZE,
    HAND_OBS_SIZE,
    JOKER_FEATURES,
    JOKER_OBS_SIZE,
    MAX_CONSUMABLE_SLOTS,
    MAX_HAND_SIZE,
    MAX_JOKER_SLOTS,
    NUM_BOSS_BLINDS,
    NUM_DECK_TYPES,
    NUM_EDITIONS,
    NUM_ENHANCEMENTS,
    NUM_HAND_TYPES,
    NUM_JOKER_IDS,
    NUM_RANKS,
    NUM_SEALS,
    NUM_SUITS,
    NUM_VOUCHERS,
    SHOP_OBS_SIZE,
    STATUS_SIZE,
    JOKER_EDITION_FEATURES,
    MAX_JOKER_POSITION,
)

_STATUS_NAMES = [
    "money", "ante", "blind_target", "hands_remaining",
    "discards_remaining", "hand_size", "current_score", "interest_cap",
    "round_number", "is_small_blind", "is_big_blind", "is_boss_blind",
    "phase_blind_select", "phase_shop", "phase_hand",
]

_CARD_COMPONENT_NAMES: list[str] = (
    [f"rank_{r}" for r in range(NUM_RANKS)]
    + [f"suit_{s}" for s in range(NUM_SUITS)]
    + [f"enhancement_{e}" for e in range(NUM_ENHANCEMENTS)]
    + [f"edition_{e}" for e in range(NUM_EDITIONS)]
    + [f"seal_{s}" for s in range(NUM_SEALS)]
)


def build_feature_names(obs_dim: int | None = None) -> list[str]:
    """Generate human-readable names for the full flat observation.

    The observation keys are concatenated in alphabetical order (same
    order as ``FlattenObservation``):

        boss_blind, consumables, deck_composition, deck_type_encoding,
        hand, hand_levels, jokers, shop, status, vouchers
    """
    names: list[str] = []

    for i in range(NUM_BOSS_BLINDS):
        names.append(f"boss_blind_{i}")

    for slot in range(MAX_CONSUMABLE_SLOTS):
        for f in range(CONSUMABLE_FEATURES):
            names.append(f"consumable_{slot}_id_{f}")

    for i in range(DECK_COMPOSITION_SIZE):
        suit = i // NUM_RANKS
        rank = i % NUM_RANKS
        names.append(f"deck_suit{suit}_rank{rank}")

    for i in range(NUM_DECK_TYPES):
        names.append(f"deck_type_{i}")

    for card_idx in range(MAX_HAND_SIZE):
        for comp_name in _CARD_COMPONENT_NAMES:
            names.append(f"hand_card_{card_idx}_{comp_name}")

    for i in range(NUM_HAND_TYPES):
        names.append(f"hand_level_{i}")

    for slot in range(MAX_JOKER_SLOTS):
        for j in range(NUM_JOKER_IDS):
            names.append(f"joker_{slot}_id_{j}")
        for e in range(JOKER_EDITION_FEATURES):
            names.append(f"joker_{slot}_edition_{e}")
        for p in range(MAX_JOKER_POSITION):
            names.append(f"joker_{slot}_pos_{p}")

    for i in range(SHOP_OBS_SIZE):
        names.append(f"shop_{i}")

    for i, sname in enumerate(_STATUS_NAMES):
        names.append(f"status_{sname}")

    for i in range(NUM_VOUCHERS):
        names.append(f"voucher_{i}")

    if obs_dim is not None and len(names) < obs_dim:
        for i in range(len(names), obs_dim):
            names.append(f"feature_{i}")

    return names
