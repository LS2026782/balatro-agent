"""Deck construction and deck-specific rules.

Provides ``DeckBuilder`` which constructs the starting card list for each
of the 15 deck types, and a ``DeckModifiers`` dataclass capturing all
rule changes that a deck introduces.  The ``apply_modifiers`` function
applies those modifiers to a ``GameState`` at the start of a run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from balatro.engine.models import (
    Card,
    DeckType,
    GameState,
    Rank,
    SpectralCard,
    Suit,
    TarotCard,
    Voucher,
)
from balatro.engine.rng import SeededRNG
from balatro.engine.vouchers import apply_voucher


@dataclass
class DeckModifiers:
    """All rule modifications introduced by a deck choice."""

    # Resource modifiers
    extra_discards: int = 0
    extra_hands: int = 0
    fewer_hands: int = 0
    extra_money: int = 0
    extra_hand_size: int = 0
    extra_joker_slots: int = 0
    fewer_joker_slots: int = 0
    fewer_consumable_slots: int = 0

    # Economy modifiers
    no_interest: bool = False
    money_per_remaining_hand: int = 0
    money_per_remaining_discard: int = 0
    money_loss_per_discard_used: int = 0

    # Scoring modifiers
    plasma_scoring: bool = False
    ante_scaling_x2: bool = False

    # Special rules
    double_tag_on_boss: bool = False
    spectral_cards_in_arcana: bool = False

    # Starting bonuses
    starting_voucher: str | None = None
    starting_vouchers: list[str] = field(default_factory=list)
    starting_consumables: list[tuple[str, str]] = field(default_factory=list)
    starting_consumable: tuple[str, str] | None = None


class DeckBuilder:
    """Constructs starting decks and applies deck-specific rules."""

    def build_deck(
        self,
        deck_type: DeckType,
        rng: SeededRNG | None = None,
    ) -> tuple[list[Card], DeckModifiers]:
        """Return the starting deck and any rule modifications."""
        match deck_type:
            case DeckType.RED:
                return self._standard_52(), DeckModifiers(extra_discards=1)
            case DeckType.BLUE:
                return self._standard_52(), DeckModifiers(extra_hands=1)
            case DeckType.YELLOW:
                return self._standard_52(), DeckModifiers(extra_money=10)
            case DeckType.GREEN:
                return self._standard_52(), DeckModifiers(
                    no_interest=True,
                    money_per_remaining_hand=1,
                    money_per_remaining_discard=1,
                    money_loss_per_discard_used=1,
                )
            case DeckType.BLACK:
                return self._standard_52(), DeckModifiers(
                    extra_joker_slots=1, fewer_hands=1,
                )
            case DeckType.MAGIC:
                return self._standard_52(), DeckModifiers(
                    starting_voucher="Crystal Ball",
                    starting_consumables=[
                        ("The Fool", "Tarot"),
                        ("The Fool", "Tarot"),
                    ],
                )
            case DeckType.NEBULA:
                return self._standard_52(), DeckModifiers(
                    starting_voucher="Telescope",
                    fewer_consumable_slots=1,
                )
            case DeckType.GHOST:
                return self._standard_52(), DeckModifiers(
                    spectral_cards_in_arcana=True,
                    starting_consumable=("Hex", "Spectral"),
                )
            case DeckType.ABANDONED:
                return self._no_face_cards_deck(), DeckModifiers()
            case DeckType.CHECKERED:
                return self._checkered_deck(), DeckModifiers()
            case DeckType.ANAGLYPH:
                return self._standard_52(), DeckModifiers(
                    double_tag_on_boss=True,
                )
            case DeckType.PAINTED:
                return self._standard_52(), DeckModifiers(
                    extra_hand_size=2, fewer_joker_slots=1,
                )
            case DeckType.PLASMA:
                return self._standard_52(), DeckModifiers(
                    plasma_scoring=True, ante_scaling_x2=True,
                )
            case DeckType.ERRATIC:
                if rng is None:
                    rng = SeededRNG(0)
                return self._erratic_deck(rng), DeckModifiers()
            case DeckType.ZODIAC:
                return self._standard_52(), DeckModifiers(
                    starting_vouchers=[
                        "Telescope", "Overstock", "Crystal Ball",
                    ],
                )
            case _:
                return self._standard_52(), DeckModifiers()

    def _standard_52(self) -> list[Card]:
        """Build a standard 52-card deck."""
        cards: list[Card] = []
        for suit in Suit:
            for rank in Rank:
                cards.append(Card(rank=rank, suit=suit))
        return cards

    def _no_face_cards_deck(self) -> list[Card]:
        """Abandoned Deck: no J, Q, K — 40 cards."""
        return [
            c for c in self._standard_52()
            if c.rank not in (Rank.JACK, Rank.QUEEN, Rank.KING)
        ]

    def _checkered_deck(self) -> list[Card]:
        """Checkered Deck: 26 Spades + 26 Hearts (2 of each rank per suit)."""
        cards: list[Card] = []
        for rank in Rank:
            cards.append(Card(rank=rank, suit=Suit.SPADES))
            cards.append(Card(rank=rank, suit=Suit.SPADES))
            cards.append(Card(rank=rank, suit=Suit.HEARTS))
            cards.append(Card(rank=rank, suit=Suit.HEARTS))
        return cards

    def _erratic_deck(self, rng: SeededRNG) -> list[Card]:
        """Erratic Deck: 52 cards with random ranks and suits."""
        ranks = list(Rank)
        suits = list(Suit)
        cards: list[Card] = []
        for _ in range(52):
            rank = rng.choice(ranks)
            suit = rng.choice(suits)
            cards.append(Card(rank=rank, suit=suit))
        return cards


def apply_modifiers(mods: DeckModifiers, state: GameState) -> None:
    """Apply deck modifiers to a GameState at the start of a run."""
    state.discards_remaining += mods.extra_discards
    state.hands_remaining += mods.extra_hands
    state.hands_remaining = max(1, state.hands_remaining - mods.fewer_hands)
    state.money += mods.extra_money
    state.hand_size += mods.extra_hand_size
    state.max_joker_slots += mods.extra_joker_slots
    state.max_joker_slots = max(
        1, state.max_joker_slots - mods.fewer_joker_slots,
    )
    state.max_consumable_slots = max(
        0, state.max_consumable_slots - mods.fewer_consumable_slots,
    )

    if mods.starting_voucher:
        v = Voucher(
            voucher_id=0, name=mods.starting_voucher, description="",
        )
        apply_voucher(v, state)

    for voucher_name in mods.starting_vouchers:
        v = Voucher(voucher_id=0, name=voucher_name, description="")
        apply_voucher(v, state)

    for name, ctype in mods.starting_consumables:
        if ctype == "Tarot":
            state.consumables.append(
                TarotCard(tarot_id=0, name=name, description=""),
            )

    if mods.starting_consumable:
        name, ctype = mods.starting_consumable
        if ctype == "Spectral":
            state.consumables.append(
                SpectralCard(spectral_id=0, name=name, description=""),
            )
        elif ctype == "Tarot":
            state.consumables.append(
                TarotCard(tarot_id=0, name=name, description=""),
            )
