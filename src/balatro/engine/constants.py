"""All base game constants, scoring tables, and magic numbers."""

from __future__ import annotations

# Base chips and multiplier for each hand type at level 1
# Format: (base_chips, base_mult, chips_per_level, mult_per_level)
HAND_BASE_VALUES: dict[str, tuple[int, int, int, int]] = {
    "HIGH_CARD":       (5,   1,  10,  1),
    "PAIR":            (10,  2,  15,  1),
    "TWO_PAIR":        (20,  2,  20,  1),
    "THREE_OF_A_KIND": (30,  3,  20,  2),
    "STRAIGHT":        (30,  4,  30,  3),
    "FLUSH":           (35,  4,  15,  2),
    "FULL_HOUSE":      (40,  4,  25,  3),
    "FOUR_OF_A_KIND":  (60,  7,  30,  3),
    "STRAIGHT_FLUSH":  (100, 8,  40,  4),
    "ROYAL_FLUSH":     (100, 8,  40,  4),
    "FIVE_OF_A_KIND":  (120, 12, 35,  3),
    "FLUSH_HOUSE":     (140, 14, 40,  4),
    "FLUSH_FIVE":      (160, 16, 40,  4),
}

# Ante base blind requirements (ante 1-8)
ANTE_BASE_SCORES: list[int] = [
    300,    # Ante 1
    800,    # Ante 2
    2800,   # Ante 3
    6000,   # Ante 4
    11000,  # Ante 5
    20000,  # Ante 6
    35000,  # Ante 7
    50000,  # Ante 8
]

# Blind multipliers applied to ante base score
BLIND_SCORE_MULTIPLIERS: dict[str, float] = {
    "SMALL": 1.0,
    "BIG": 1.5,
}

# Money rewards for defeating blinds
BLIND_REWARDS: dict[str, int] = {
    "SMALL": 3,
    "BIG": 4,
}

# Shop constants
BASE_SHOP_SLOTS: int = 2
REROLL_BASE_COST: int = 5
BOOSTER_PACK_SLOTS: int = 2

# Economy constants
BASE_INTEREST_CAP: int = 5
SEED_MONEY_CAP: int = 10
MONEY_TREE_CAP: int = 20
INTEREST_THRESHOLD: int = 5

# Starting values
STARTING_MONEY: int = 4
STARTING_HANDS: int = 4
STARTING_DISCARDS: int = 3
STARTING_HAND_SIZE: int = 8
STARTING_JOKER_SLOTS: int = 5
STARTING_CONSUMABLE_SLOTS: int = 2

# Card enhancement values
ENHANCEMENT_VALUES: dict[str, dict[str, float | int]] = {
    "BONUS":  {"chips": 30},
    "MULT":   {"mult": 4},
    "WILD":   {},
    "GLASS":  {"x_mult": 2.0, "destroy_chance": 0.25},
    "STEEL":  {"x_mult": 1.5},
    "STONE":  {"chips": 50},
    "GOLD":   {"money": 3},
    "LUCKY":  {"mult_chance": 0.2, "mult_bonus": 20, "money_chance": 1 / 15, "money_bonus": 20},
}

# Edition values
EDITION_VALUES: dict[str, dict[str, float | int]] = {
    "FOIL":        {"chips": 50},
    "HOLOGRAPHIC": {"mult": 10},
    "POLYCHROME":  {"x_mult": 1.5},
    "NEGATIVE":    {"joker_slots": 1},
}

# Joker rarity weights for shop generation
JOKER_RARITY_WEIGHTS: dict[str, float] = {
    "COMMON":    0.70,
    "UNCOMMON":  0.25,
    "RARE":      0.05,
    "LEGENDARY": 0.003,
}

# Maximum cards that can be played/selected
MAX_CARDS_PLAYED: int = 5
MIN_WORD_LENGTH: int = 1

# Chip values for each rank (J/Q/K = 10, Ace = 11, number cards = face value)
RANK_CHIP_VALUES: dict[int, int] = {
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    8: 8,
    9: 9,
    10: 10,
    11: 10,   # Jack
    12: 10,   # Queen
    13: 10,   # King
    14: 11,   # Ace
}
