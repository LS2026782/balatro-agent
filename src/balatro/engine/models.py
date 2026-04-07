"""All data models, enumerations, and dataclasses for the Balatro engine.

This module defines every data structure used across the entire engine.
Every entity in Balatro — cards, Jokers, consumables, vouchers, blinds —
is represented as a typed, immutable or controlled-mutation data structure.
"""

from __future__ import annotations

from enum import Enum, IntEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from balatro.engine.constants import RANK_CHIP_VALUES


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Suit(IntEnum):
    """Card suits. Integer values used for observation encoding."""

    SPADES = 0
    HEARTS = 1
    CLUBS = 2
    DIAMONDS = 3


class Rank(IntEnum):
    """Card ranks. Values are ordinal (2-14) for unique identification.

    Chip values (J/Q/K = 10, Ace = 11) are stored in RANK_CHIP_VALUES because
    Python IntEnum requires unique member values.
    """

    # TODO: VERIFY — build instructions specify chip values (J/Q/K/10 all = 10)
    # as IntEnum values, but IntEnum requires unique values. Using ordinal
    # values (2-14) instead, with a separate RANK_CHIP_VALUES mapping.
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14


class Enhancement(IntEnum):
    """Card enhancements applied via Tarot cards."""

    NONE = 0
    BONUS = 1       # +30 chips
    MULT = 2        # +4 mult
    WILD = 3        # counts as all suits
    GLASS = 4       # x2 mult, 1/4 chance to destroy
    STEEL = 5       # x1.5 mult while held in hand
    STONE = 6       # +50 chips, no rank or suit
    GOLD = 7        # $3 when held at end of round
    LUCKY = 8       # 1/5 chance +20 mult, 1/15 chance $20


class Edition(IntEnum):
    """Card or Joker editions affecting scoring."""

    NONE = 0
    FOIL = 1        # +50 chips
    HOLOGRAPHIC = 2  # +10 mult
    POLYCHROME = 3  # x1.5 mult
    NEGATIVE = 4    # +1 joker slot (Jokers only)


class Seal(IntEnum):
    """Card seals providing special effects."""

    NONE = 0
    GOLD = 1        # $3 when played and scored
    RED = 2         # retrigger card once
    BLUE = 3        # creates Planet card when held at end of round
    PURPLE = 4      # creates Tarot card when discarded


class HandType(IntEnum):
    """All poker hand types recognized by Balatro, ordered by base strength."""

    HIGH_CARD = 0
    PAIR = 1
    TWO_PAIR = 2
    THREE_OF_A_KIND = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    FOUR_OF_A_KIND = 7
    STRAIGHT_FLUSH = 8
    ROYAL_FLUSH = 9
    FIVE_OF_A_KIND = 10
    FLUSH_HOUSE = 11
    FLUSH_FIVE = 12


class GamePhase(Enum):
    """Discrete game phases controlling available actions."""

    BLIND_SELECT = "blind_select"
    HAND = "hand"
    SHOP = "shop"
    PACK_OPEN = "pack_open"
    GAME_OVER = "game_over"


class BlindType(IntEnum):
    """Types of blinds within an ante."""

    SMALL = 0
    BIG = 1
    BOSS = 2


class DeckType(Enum):
    """All 15 base decks in Balatro."""

    RED = "red"
    BLUE = "blue"
    YELLOW = "yellow"
    GREEN = "green"
    BLACK = "black"
    MAGIC = "magic"
    NEBULA = "nebula"
    GHOST = "ghost"
    ABANDONED = "abandoned"
    CHECKERED = "checkered"
    ANAGLYPH = "anaglyph"
    PAINTED = "painted"
    PLASMA = "plasma"
    ERRATIC = "erratic"
    ZODIAC = "zodiac"


class Stake(IntEnum):
    """Difficulty tiers. This project focuses on WHITE only."""

    WHITE = 0
    RED = 1
    GREEN = 2
    BLACK = 3
    BLUE = 4
    PURPLE = 5
    ORANGE = 6
    GOLD = 7


class JokerRarity(IntEnum):
    """Joker rarity tiers affecting shop appearance probability."""

    COMMON = 0
    UNCOMMON = 1
    RARE = 2
    LEGENDARY = 3


# ---------------------------------------------------------------------------
# Ordinal mapping for hand evaluation (straights, ordering)
# ---------------------------------------------------------------------------

RANK_ORDER: dict[Rank, int] = {
    Rank.ACE: 14,
    Rank.KING: 13,
    Rank.QUEEN: 12,
    Rank.JACK: 11,
    Rank.TEN: 10,
    Rank.NINE: 9,
    Rank.EIGHT: 8,
    Rank.SEVEN: 7,
    Rank.SIX: 6,
    Rank.FIVE: 5,
    Rank.FOUR: 4,
    Rank.THREE: 3,
    Rank.TWO: 2,
}


# ---------------------------------------------------------------------------
# Card Model
# ---------------------------------------------------------------------------


class Card(BaseModel):
    """A single playing card with all modifications tracked."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    rank: Rank
    suit: Suit
    enhancement: Enhancement = Enhancement.NONE
    edition: Edition = Edition.NONE
    seal: Seal = Seal.NONE
    base_chips: int = 0
    is_face_card: bool = False
    is_debuffed: bool = False

    def model_post_init(self, __context: Any) -> None:
        """Set base_chips from rank and determine face card status."""
        self.base_chips = RANK_CHIP_VALUES[self.rank.value]
        self.is_face_card = self.rank in (Rank.JACK, Rank.QUEEN, Rank.KING)

    def clone(self) -> Card:
        """Create a lightweight copy with a fresh id.

        Uses ``model_construct`` to bypass Pydantic validation, which is
        orders of magnitude faster than ``model_copy(deep=True)`` for
        simulation hot paths (DNA Joker, Cryptid spectral).
        """
        return Card.model_construct(
            id=str(uuid4()),
            rank=self.rank,
            suit=self.suit,
            enhancement=self.enhancement,
            edition=self.edition,
            seal=self.seal,
            base_chips=self.base_chips,
            is_face_card=self.is_face_card,
            is_debuffed=self.is_debuffed,
        )


# ---------------------------------------------------------------------------
# Joker Model
# ---------------------------------------------------------------------------


class JokerCard(BaseModel):
    """A Joker occupying a slot in the Joker rack."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    joker_id: int
    name: str
    description: str
    rarity: JokerRarity
    edition: Edition = Edition.NONE
    cost: int
    sell_value: int = 0
    internal_value: float = 0.0
    activation_phase: str = "independent"
    is_debuffed: bool = False

    def clone(self) -> JokerCard:
        """Create a lightweight copy with a fresh id.

        Uses ``model_construct`` to bypass Pydantic validation, which is
        orders of magnitude faster than ``model_copy(deep=True)`` for
        simulation hot paths (Ankh spectral).
        """
        return JokerCard.model_construct(
            id=str(uuid4()),
            joker_id=self.joker_id,
            name=self.name,
            description=self.description,
            rarity=self.rarity,
            edition=self.edition,
            cost=self.cost,
            sell_value=self.sell_value,
            internal_value=self.internal_value,
            activation_phase=self.activation_phase,
            is_debuffed=self.is_debuffed,
        )


# ---------------------------------------------------------------------------
# Consumable Models
# ---------------------------------------------------------------------------


class TarotCard(BaseModel):
    """A Tarot consumable card."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    tarot_id: int
    name: str
    description: str
    cost: int = 3


class PlanetCard(BaseModel):
    """A Planet consumable card that upgrades a hand type."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    planet_id: int
    name: str
    target_hand: HandType
    chips_add: int
    mult_add: int
    cost: int = 3


class SpectralCard(BaseModel):
    """A Spectral consumable card with powerful effects."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    spectral_id: int
    name: str
    description: str
    cost: int = 4


# ---------------------------------------------------------------------------
# Voucher Model
# ---------------------------------------------------------------------------


class Voucher(BaseModel):
    """A Voucher providing a permanent run-wide upgrade."""

    voucher_id: int
    name: str
    description: str
    cost: int = 10
    tier: int = 1
    is_purchased: bool = False


# ---------------------------------------------------------------------------
# Blind Model
# ---------------------------------------------------------------------------


class Blind(BaseModel):
    """A blind the player must defeat or skip."""

    blind_type: BlindType
    base_chips_required: int
    reward_money: int
    boss_blind_id: int | None = None
    boss_effect_name: str | None = None
    is_defeated: bool = False
    is_skipped: bool = False


# ---------------------------------------------------------------------------
# Hand Level Tracking
# ---------------------------------------------------------------------------


class HandLevel(BaseModel):
    """Tracks the level (Planet card upgrades) of a specific hand type."""

    hand_type: HandType
    level: int = 1
    base_chips: int
    base_mult: int
    chips_per_level: int
    mult_per_level: int

    @property
    def current_chips(self) -> int:
        """Total chips at the current level."""
        return self.base_chips + (self.level - 1) * self.chips_per_level

    @property
    def current_mult(self) -> int:
        """Total mult at the current level."""
        return self.base_mult + (self.level - 1) * self.mult_per_level


# ---------------------------------------------------------------------------
# Master Game State
# ---------------------------------------------------------------------------


class GameState(BaseModel):
    """Complete observable state of a Balatro run."""

    # Run configuration
    deck_type: DeckType
    stake: Stake = Stake.WHITE
    seed: int = 0

    # Progression
    current_ante: int = 1
    current_blind: BlindType = BlindType.SMALL
    game_phase: GamePhase = GamePhase.BLIND_SELECT
    is_endless: bool = False

    # Cards
    full_deck: list[Card] = []
    draw_pile: list[Card] = []
    hand: list[Card] = []
    discard_pile: list[Card] = []
    played_cards: list[Card] = []

    # Jokers
    jokers: list[JokerCard] = []
    max_joker_slots: int = 5

    # Consumables
    consumables: list[TarotCard | PlanetCard | SpectralCard] = []
    max_consumable_slots: int = 2

    # Economy
    money: int = 4
    interest_cap: int = 5
    interest_rate: float = 1.0

    # Round state
    hands_remaining: int = 4
    discards_remaining: int = 3
    hand_size: int = 8
    current_score: int = 0
    blind_target: int = 0

    # Hand levels
    hand_levels: dict[HandType, HandLevel] = {}

    # Vouchers
    active_vouchers: list[Voucher] = []

    # Tags
    pending_tags: list[Any] = []

    # Boss blind
    active_boss_effect: str | None = None

    # Shop state
    shop_slots: list[Any] = []
    shop_card_slots: int = 2
    shop_reroll_cost: int = 5
    free_rerolls: int = 0

    # Run statistics
    round_number: int = 0
    total_rounds_played: int = 0
    hand_play_counts: dict[str, int] = {}
    starting_deck_size: int = 52
    action_history: list[dict[str, Any]] = []
