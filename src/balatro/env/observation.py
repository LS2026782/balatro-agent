"""Observation space encoding for the Gymnasium environment.

Encodes ``GameState`` into a dictionary of numpy arrays matching the
structured observation space defined in the build instructions.

Encoding rules:
- Continuous values normalised to [0, 1].
- Money:  ``min(money / 200, 1.0)``
- Blind targets / current score:  ``min(log10(max(x,1)) / 10, 1.0)``
- Hand levels:  ``min(level / 20, 1.0)``
- Categorical variables:  one-hot or multi-hot encoding.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np

from balatro.engine.boss_blinds import BOSS_BLIND_HANDLERS
from balatro.engine.models import (
    BlindType,
    Card,
    DeckType,
    Edition,
    Enhancement,
    GamePhase,
    GameState,
    HandType,
    JokerCard,
    Rank,
    Seal,
    Suit,
)

# -----------------------------------------------------------------------
# Dimension constants
# -----------------------------------------------------------------------

NUM_RANKS = 13
NUM_SUITS = 4
NUM_ENHANCEMENTS = len(Enhancement)   # 9 (NONE..LUCKY)
NUM_EDITIONS = len(Edition)           # 5 (NONE..NEGATIVE)
NUM_SEALS = len(Seal)                 # 5 (NONE..PURPLE)
CARD_FEATURES = NUM_RANKS + NUM_SUITS + NUM_ENHANCEMENTS + NUM_EDITIONS + NUM_SEALS  # 36
MAX_HAND_SIZE = 8
HAND_OBS_SIZE = MAX_HAND_SIZE * CARD_FEATURES

NUM_JOKER_IDS = 150
JOKER_EDITION_FEATURES = NUM_EDITIONS  # 5
MAX_JOKER_POSITION = 5
JOKER_FEATURES = NUM_JOKER_IDS + JOKER_EDITION_FEATURES + MAX_JOKER_POSITION  # 160
MAX_JOKER_SLOTS = 5
JOKER_OBS_SIZE = MAX_JOKER_SLOTS * JOKER_FEATURES

MAX_CONSUMABLE_SLOTS = 2
CONSUMABLE_FEATURES = 52
CONSUMABLE_OBS_SIZE = MAX_CONSUMABLE_SLOTS * CONSUMABLE_FEATURES

DECK_COMPOSITION_SIZE = 52

HAND_FEATURES_SIZE = NUM_RANKS + NUM_SUITS + 8  # 13 + 4 + 8 = 25

STATUS_SIZE = 15

BOSS_BLIND_NAMES: list[str] = sorted(BOSS_BLIND_HANDLERS.keys())
NUM_BOSS_BLINDS = max(len(BOSS_BLIND_NAMES), 30)

NUM_HAND_TYPES = len(HandType)  # 13

VOUCHER_NAMES: list[str] = [
    "Seed Money", "Money Tree", "Hone", "Glow Up", "Reroll Surplus",
    "Reroll Glut", "Clearance Sale", "Liquidation", "Crystal Ball",
    "Omen Globe", "Grabber", "Nacho Tong", "Wasteful", "Recyclomancy",
    "Paint Brush", "Palette", "Observatory", "Telescope", "Overstock",
    "Overstock Plus", "Antimatter", "Magic Trick", "Illusion",
    "Tarot Merchant", "Tarot Tycoon", "Planet Merchant", "Planet Tycoon",
    "Hieroglyph", "Petroglyph", "Blank",
]
NUM_VOUCHERS = max(len(VOUCHER_NAMES), 32)

SHOP_OBS_SIZE = 362

DECK_TYPES: list[DeckType] = list(DeckType)
NUM_DECK_TYPES = len(DECK_TYPES)  # 15

JOKER_NAME_LIST: list[str] = []


def _ensure_joker_names() -> list[str]:
    """Lazily populate the global Joker name list from the registry."""
    if not JOKER_NAME_LIST:
        from balatro.engine.jokers import JOKER_HANDLERS
        JOKER_NAME_LIST.extend(sorted(JOKER_HANDLERS.keys()))
    return JOKER_NAME_LIST


# -----------------------------------------------------------------------
# Card encoding helpers
# -----------------------------------------------------------------------


def encode_card(card: Card) -> np.ndarray:
    """Encode a single card as a multi-hot vector of size ``CARD_FEATURES``."""
    vec = np.zeros(CARD_FEATURES, dtype=np.int8)
    offset = 0

    rank_idx = card.rank.value - 2  # Rank.TWO=2 → index 0
    vec[offset + rank_idx] = 1
    offset += NUM_RANKS

    vec[offset + card.suit.value] = 1
    offset += NUM_SUITS

    vec[offset + card.enhancement.value] = 1
    offset += NUM_ENHANCEMENTS

    vec[offset + card.edition.value] = 1
    offset += NUM_EDITIONS

    vec[offset + card.seal.value] = 1
    return vec


def encode_hand(cards: list[Card], max_slots: int = MAX_HAND_SIZE) -> np.ndarray:
    """Encode up to *max_slots* cards into a flat multi-hot vector."""
    vec = np.zeros(max_slots * CARD_FEATURES, dtype=np.int8)
    for i, card in enumerate(cards[:max_slots]):
        start = i * CARD_FEATURES
        vec[start:start + CARD_FEATURES] = encode_card(card)
    return vec


# -----------------------------------------------------------------------
# Hand feature encoding (engineered features for RL)
# -----------------------------------------------------------------------


def _has_straight_window(rank_presence: list[bool], window: int) -> bool:
    """Check if any *window*-length consecutive run exists in rank_presence.

    ``rank_presence`` is a 14-element array where index 0 is ace-low and
    indices 1–13 map to ranks TWO through ACE.
    """
    for start in range(len(rank_presence) - window + 1):
        if all(rank_presence[start:start + window]):
            return True
    return False


def encode_hand_features(cards: list[Card]) -> np.ndarray:
    """Compute engineered hand-evaluation features for the current hand.

    Returns a float32 vector of size ``HAND_FEATURES_SIZE`` (25):

    - [0:13]  Rank frequency (count / 8 for each of the 13 ranks)
    - [13:17] Suit frequency (count / 8 for each of the 4 suits)
    - [17]    has_pair
    - [18]    has_two_pair
    - [19]    has_three_of_a_kind
    - [20]    has_four_of_a_kind
    - [21]    has_flush_draw  (4+ cards share a suit)
    - [22]    has_flush       (5+ cards share a suit)
    - [23]    has_straight_draw (4 consecutive ranks)
    - [24]    has_straight      (5 consecutive ranks)
    """
    vec = np.zeros(HAND_FEATURES_SIZE, dtype=np.float32)
    if not cards:
        return vec

    rank_counts = np.zeros(NUM_RANKS, dtype=np.float32)
    suit_counts = np.zeros(NUM_SUITS, dtype=np.float32)

    for card in cards:
        rank_counts[card.rank.value - 2] += 1.0
        suit_counts[card.suit.value] += 1.0

    vec[0:NUM_RANKS] = rank_counts / 8.0
    vec[NUM_RANKS:NUM_RANKS + NUM_SUITS] = suit_counts / 8.0

    offset = NUM_RANKS + NUM_SUITS

    pairs = int(np.sum(rank_counts >= 2))
    vec[offset] = 1.0 if pairs >= 1 else 0.0       # has_pair
    vec[offset + 1] = 1.0 if pairs >= 2 else 0.0   # has_two_pair
    vec[offset + 2] = 1.0 if np.any(rank_counts >= 3) else 0.0  # has_three_of_a_kind
    vec[offset + 3] = 1.0 if np.any(rank_counts >= 4) else 0.0  # has_four_of_a_kind

    max_suit = float(np.max(suit_counts))
    vec[offset + 4] = 1.0 if max_suit >= 4 else 0.0  # has_flush_draw
    vec[offset + 5] = 1.0 if max_suit >= 5 else 0.0  # has_flush

    # 14-element presence array: index 0 = ace-low, indices 1–13 = TWO–ACE
    rank_presence = [False] * 14
    for card in cards:
        rank_presence[card.rank.value - 1] = True
    if rank_presence[13]:  # ACE present → also fills ace-low slot
        rank_presence[0] = True

    vec[offset + 6] = 1.0 if _has_straight_window(rank_presence, 4) else 0.0
    vec[offset + 7] = 1.0 if _has_straight_window(rank_presence, 5) else 0.0

    return vec


# -----------------------------------------------------------------------
# Joker encoding
# -----------------------------------------------------------------------


def encode_joker(joker: JokerCard, position: int) -> np.ndarray:
    """Encode a single Joker as a multi-hot vector of size ``JOKER_FEATURES``."""
    names = _ensure_joker_names()
    vec = np.zeros(JOKER_FEATURES, dtype=np.int8)
    offset = 0

    try:
        idx = names.index(joker.name)
    except ValueError:
        idx = 0
    vec[offset + idx] = 1
    offset += NUM_JOKER_IDS

    vec[offset + joker.edition.value] = 1
    offset += JOKER_EDITION_FEATURES

    pos = min(position, MAX_JOKER_POSITION - 1)
    vec[offset + pos] = 1
    return vec


def encode_jokers(jokers: list[JokerCard]) -> np.ndarray:
    """Encode up to ``MAX_JOKER_SLOTS`` Jokers."""
    vec = np.zeros(JOKER_OBS_SIZE, dtype=np.int8)
    for i, joker in enumerate(jokers[:MAX_JOKER_SLOTS]):
        start = i * JOKER_FEATURES
        vec[start:start + JOKER_FEATURES] = encode_joker(joker, i)
    return vec


# -----------------------------------------------------------------------
# Consumable encoding
# -----------------------------------------------------------------------

_CONSUMABLE_NAMES: list[str] = [
    "The Fool", "The Magician", "The High Priestess", "The Empress",
    "The Emperor", "The Hierophant", "The Lovers", "The Chariot",
    "Justice", "The Hermit", "Wheel of Fortune", "Strength",
    "The Hanged Man", "Death", "Temperance", "The Devil",
    "The Tower", "The Star", "The Moon", "The Sun", "Judgement",
    "The World",
    "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn",
    "Uranus", "Neptune", "Pluto", "Planet X", "Ceres", "Eris",
    "Familiar", "Grim", "Incantation", "Talisman", "Aura",
    "Wraith", "Sigil", "Ouija", "Ectoplasm", "Immolate",
    "Ankh", "Deja Vu", "Hex", "Trance", "Medium",
    "Cryptid", "The Soul", "Black Hole",
]


def encode_consumables(consumables: list[Any]) -> np.ndarray:
    """Encode up to ``MAX_CONSUMABLE_SLOTS`` consumables."""
    vec = np.zeros(CONSUMABLE_OBS_SIZE, dtype=np.int8)
    for i, cons in enumerate(consumables[:MAX_CONSUMABLE_SLOTS]):
        start = i * CONSUMABLE_FEATURES
        try:
            idx = _CONSUMABLE_NAMES.index(cons.name)
        except (ValueError, AttributeError):
            idx = 0
        if idx < CONSUMABLE_FEATURES:
            vec[start + idx] = 1
    return vec


# -----------------------------------------------------------------------
# Deck composition
# -----------------------------------------------------------------------


def encode_deck_composition(full_deck: list[Card]) -> np.ndarray:
    """52-card frequency vector (how many of each canonical card exist)."""
    vec = np.zeros(DECK_COMPOSITION_SIZE, dtype=np.float32)
    for card in full_deck:
        suit_idx = card.suit.value  # 0..3
        rank_idx = card.rank.value - 2  # 0..12
        slot = suit_idx * NUM_RANKS + rank_idx
        if slot < DECK_COMPOSITION_SIZE:
            vec[slot] += 1.0
    return vec


# -----------------------------------------------------------------------
# Status encoding
# -----------------------------------------------------------------------


def _log_norm(value: float, divisor: float = 10.0) -> float:
    """Normalise a value via log10, clipped to [0, 1]."""
    if value <= 0:
        return 0.0
    return min(math.log10(max(value, 1.0)) / divisor, 1.0)


def encode_status(state: GameState) -> np.ndarray:
    """Encode 15 normalised status features."""
    vec = np.zeros(STATUS_SIZE, dtype=np.float32)
    vec[0] = min(state.money / 200.0, 1.0)
    vec[1] = min(state.current_ante / 8.0, 1.0)
    vec[2] = _log_norm(state.blind_target)
    vec[3] = min(state.hands_remaining / 10.0, 1.0)
    vec[4] = min(state.discards_remaining / 8.0, 1.0)
    vec[5] = min(state.hand_size / 12.0, 1.0)
    vec[6] = _log_norm(state.current_score)
    vec[7] = min(state.interest_cap / 20.0, 1.0)
    vec[8] = min(state.round_number / 50.0, 1.0)

    vec[9] = 1.0 if state.current_blind == BlindType.SMALL else 0.0
    vec[10] = 1.0 if state.current_blind == BlindType.BIG else 0.0
    vec[11] = 1.0 if state.current_blind == BlindType.BOSS else 0.0

    vec[12] = 1.0 if state.game_phase == GamePhase.BLIND_SELECT else 0.0
    vec[13] = 1.0 if state.game_phase == GamePhase.SHOP else 0.0
    vec[14] = 1.0 if state.game_phase == GamePhase.HAND else 0.0
    return vec


# -----------------------------------------------------------------------
# Boss blind encoding
# -----------------------------------------------------------------------


def encode_boss_blind(state: GameState) -> np.ndarray:
    """One-hot of the active boss blind (30 slots)."""
    vec = np.zeros(NUM_BOSS_BLINDS, dtype=np.int8)
    if state.active_boss_effect:
        try:
            idx = BOSS_BLIND_NAMES.index(state.active_boss_effect)
            vec[idx] = 1
        except ValueError:
            pass
    return vec


# -----------------------------------------------------------------------
# Hand levels encoding
# -----------------------------------------------------------------------


def encode_hand_levels(state: GameState) -> np.ndarray:
    """Normalised level for each of the 13 hand types."""
    vec = np.zeros(NUM_HAND_TYPES, dtype=np.float32)
    for ht in HandType:
        hl = state.hand_levels.get(ht)
        if hl is not None:
            vec[ht.value] = min(hl.level / 20.0, 1.0)
    return vec


# -----------------------------------------------------------------------
# Voucher encoding
# -----------------------------------------------------------------------


def encode_vouchers(state: GameState) -> np.ndarray:
    """Multi-hot of active vouchers (32 slots)."""
    vec = np.zeros(NUM_VOUCHERS, dtype=np.int8)
    for v in state.active_vouchers:
        try:
            idx = VOUCHER_NAMES.index(v.name)
            vec[idx] = 1
        except ValueError:
            pass
    return vec


# -----------------------------------------------------------------------
# Shop encoding (placeholder — populated only in SHOP phase)
# -----------------------------------------------------------------------


def encode_shop(state: GameState) -> np.ndarray:
    """Encode shop offerings (362 bits). Zeros when not in SHOP phase."""
    return np.zeros(SHOP_OBS_SIZE, dtype=np.int8)


# -----------------------------------------------------------------------
# Deck type encoding
# -----------------------------------------------------------------------


def encode_deck_type(state: GameState) -> np.ndarray:
    """One-hot encoding of the 15 deck types."""
    vec = np.zeros(NUM_DECK_TYPES, dtype=np.int8)
    try:
        idx = DECK_TYPES.index(state.deck_type)
        vec[idx] = 1
    except ValueError:
        pass
    return vec


# -----------------------------------------------------------------------
# Full observation encoding
# -----------------------------------------------------------------------


def encode_observation(state: GameState) -> dict[str, np.ndarray]:
    """Convert a ``GameState`` into the full observation dictionary."""
    return {
        "hand": encode_hand(state.hand),
        "hand_features": encode_hand_features(state.hand),
        "jokers": encode_jokers(state.jokers),
        "consumables": encode_consumables(state.consumables),
        "deck_composition": encode_deck_composition(state.full_deck),
        "status": encode_status(state),
        "boss_blind": encode_boss_blind(state),
        "hand_levels": encode_hand_levels(state),
        "vouchers": encode_vouchers(state),
        "shop": encode_shop(state),
        "deck_type_encoding": encode_deck_type(state),
    }
