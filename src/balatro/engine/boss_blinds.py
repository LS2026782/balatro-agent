"""Boss Blind modifier implementations.

Each boss blind is a ``BossBlindHandler`` subclass with ``activate`` and
``deactivate`` methods.  Handlers are registered by name so the engine
can look them up at runtime.  All effects are suppressible by the Chicot
Joker.
"""

from __future__ import annotations

import random
from typing import Any

from balatro.engine.events import EventBus
from balatro.engine.models import (
    Enhancement,
    GameState,
    HandType,
    Rank,
    Suit,
)


# ======================================================================
# Registry
# ======================================================================

BOSS_BLIND_HANDLERS: dict[str, type[BossBlindHandler]] = {}


def _register_boss(name: str) -> Any:
    """Decorator to register a boss blind handler class."""
    def wrapper(cls: type[BossBlindHandler]) -> type[BossBlindHandler]:
        BOSS_BLIND_HANDLERS[name] = cls
        return cls
    return wrapper


# ======================================================================
# Base class
# ======================================================================


class BossBlindHandler:
    """Base class for Boss Blind effects."""

    name: str = ""

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        """Apply the boss blind's effect at start of blind."""

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        """Remove the boss blind's effect when blind ends."""

    def on_hand_played(self, state: GameState) -> None:
        """Called after each hand is played during this blind."""

    def on_cards_drawn(self, state: GameState) -> None:
        """Called after cards are drawn."""

    def is_hand_valid(self, state: GameState, played_cards: list[Any]) -> bool:
        """Check if a played hand satisfies the boss constraint."""
        return True

    def debuff_cards(self, state: GameState) -> None:
        """Mark cards as debuffed for scoring purposes."""

    def get_score_multiplier(self) -> float:
        """Return score multiplier for the blind target."""
        return 1.0


def is_boss_suppressed(state: GameState) -> bool:
    """Check if Chicot Joker suppresses the boss blind."""
    return any(j.name == "Chicot" for j in state.jokers)


def create_boss_handler(name: str) -> BossBlindHandler:
    """Instantiate a boss blind handler by name."""
    cls = BOSS_BLIND_HANDLERS.get(name)
    if cls is None:
        return BossBlindHandler()
    return cls()


# ======================================================================
# Debuff Bosses
# ======================================================================


@_register_boss("The Club")
class TheClubBoss(BossBlindHandler):
    """All Club cards are debuffed."""

    name = "The Club"

    def debuff_cards(self, state: GameState) -> None:
        for card in state.hand:
            if card.suit == Suit.CLUBS:
                card.is_debuffed = True

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        for card in state.hand + state.full_deck:
            card.is_debuffed = False


@_register_boss("The Goad")
class TheGoadBoss(BossBlindHandler):
    """All Spade cards are debuffed."""

    name = "The Goad"

    def debuff_cards(self, state: GameState) -> None:
        for card in state.hand:
            if card.suit == Suit.SPADES:
                card.is_debuffed = True

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        for card in state.hand + state.full_deck:
            card.is_debuffed = False


@_register_boss("The Window")
class TheWindowBoss(BossBlindHandler):
    """All Diamond cards are debuffed."""

    name = "The Window"

    def debuff_cards(self, state: GameState) -> None:
        for card in state.hand:
            if card.suit == Suit.DIAMONDS:
                card.is_debuffed = True

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        for card in state.hand + state.full_deck:
            card.is_debuffed = False


@_register_boss("The Head")
class TheHeadBoss(BossBlindHandler):
    """All Heart cards are debuffed."""

    name = "The Head"

    def debuff_cards(self, state: GameState) -> None:
        for card in state.hand:
            if card.suit == Suit.HEARTS:
                card.is_debuffed = True

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        for card in state.hand + state.full_deck:
            card.is_debuffed = False


@_register_boss("The Plant")
class ThePlantBoss(BossBlindHandler):
    """All face cards are debuffed."""

    name = "The Plant"

    def debuff_cards(self, state: GameState) -> None:
        for card in state.hand:
            if card.is_face_card:
                card.is_debuffed = True

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        for card in state.hand + state.full_deck:
            card.is_debuffed = False


@_register_boss("The Pillar")
class ThePillarBoss(BossBlindHandler):
    """Cards played previously this ante are debuffed."""

    name = "The Pillar"
    _played_ids: set[str]

    def __init__(self) -> None:
        self._played_ids = set()

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        self._played_ids = set()

    def on_hand_played(self, state: GameState) -> None:
        for card in state.played_cards:
            self._played_ids.add(card.id)

    def debuff_cards(self, state: GameState) -> None:
        for card in state.hand:
            if card.id in self._played_ids:
                card.is_debuffed = True

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        for card in state.hand + state.full_deck:
            card.is_debuffed = False


# ======================================================================
# Score Modifier Bosses
# ======================================================================


@_register_boss("The Wall")
class TheWallBoss(BossBlindHandler):
    """Blind requirement is doubled."""

    name = "The Wall"

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        state.blind_target *= 2

    def get_score_multiplier(self) -> float:
        return 2.0


@_register_boss("The Flint")
class TheFlintBoss(BossBlindHandler):
    """Base Chips and Mult of played hand are halved."""

    name = "The Flint"
    _original_levels: dict[HandType, tuple[int, int]]

    def __init__(self) -> None:
        self._original_levels = {}

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        for ht, hl in state.hand_levels.items():
            self._original_levels[ht] = (hl.base_chips, hl.base_mult)
            hl.base_chips = max(1, hl.base_chips // 2)
            hl.base_mult = max(1, hl.base_mult // 2)

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        for ht, (bc, bm) in self._original_levels.items():
            if ht in state.hand_levels:
                state.hand_levels[ht].base_chips = bc
                state.hand_levels[ht].base_mult = bm


@_register_boss("Violet Vessel")
class VioletVesselBoss(BossBlindHandler):
    """Very large blind requirement (x6)."""

    name = "Violet Vessel"

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        state.blind_target *= 6

    def get_score_multiplier(self) -> float:
        return 6.0


# ======================================================================
# Hand Restriction Bosses
# ======================================================================


@_register_boss("The Psychic")
class ThePsychicBoss(BossBlindHandler):
    """Must play exactly 5 cards."""

    name = "The Psychic"

    def is_hand_valid(
        self, state: GameState, played_cards: list[Any],
    ) -> bool:
        return len(played_cards) == 5


@_register_boss("The Eye")
class TheEyeBoss(BossBlindHandler):
    """No hand type can be repeated this round."""

    name = "The Eye"
    _played_types: set[HandType]

    def __init__(self) -> None:
        self._played_types = set()

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        self._played_types = set()

    def record_hand_type(self, hand_type: HandType) -> None:
        """Record a played hand type."""
        self._played_types.add(hand_type)

    def is_hand_type_allowed(self, hand_type: HandType) -> bool:
        """Check if this hand type has already been played."""
        return hand_type not in self._played_types

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        self._played_types = set()


@_register_boss("The Mouth")
class TheMouthBoss(BossBlindHandler):
    """Only one hand type allowed this round (set by first hand played)."""

    name = "The Mouth"
    _locked_type: HandType | None

    def __init__(self) -> None:
        self._locked_type = None

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        self._locked_type = None

    def lock_hand_type(self, hand_type: HandType) -> None:
        """Lock the only allowed hand type."""
        if self._locked_type is None:
            self._locked_type = hand_type

    def is_hand_type_allowed(self, hand_type: HandType) -> bool:
        """Check if hand type matches the locked type."""
        if self._locked_type is None:
            return True
        return hand_type == self._locked_type

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        self._locked_type = None


@_register_boss("The Needle")
class TheNeedleBoss(BossBlindHandler):
    """Only 1 hand this round."""

    name = "The Needle"

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        state.hands_remaining = 1

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        pass


# ======================================================================
# Resource Modifier Bosses
# ======================================================================


@_register_boss("The Manacle")
class TheManacleBoss(BossBlindHandler):
    """-1 hand size for the duration of this blind."""

    name = "The Manacle"
    _original_hand_size: int

    def __init__(self) -> None:
        self._original_hand_size = 0

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        self._original_hand_size = state.hand_size
        state.hand_size = max(1, state.hand_size - 1)

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        state.hand_size = self._original_hand_size


@_register_boss("The Water")
class TheWaterBoss(BossBlindHandler):
    """-1 discard for the duration of this blind."""

    name = "The Water"
    _original_discards: int

    def __init__(self) -> None:
        self._original_discards = 0

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        self._original_discards = state.discards_remaining
        state.discards_remaining = max(0, state.discards_remaining - 1)

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        state.discards_remaining = self._original_discards


# ======================================================================
# Post-Hand Effect Bosses
# ======================================================================


@_register_boss("The Hook")
class TheHookBoss(BossBlindHandler):
    """After playing a hand, discard 2 random cards from hand."""

    name = "The Hook"

    def on_hand_played(self, state: GameState) -> None:
        if len(state.hand) >= 2:
            victims = random.sample(state.hand, 2)
            for v in victims:
                state.hand.remove(v)
                state.discard_pile.append(v)
        elif state.hand:
            state.discard_pile.extend(state.hand)
            state.hand.clear()


@_register_boss("The Serpent")
class TheSerpentBoss(BossBlindHandler):
    """After playing or discarding, draw 3 extra cards."""

    name = "The Serpent"

    def on_hand_played(self, state: GameState) -> None:
        drawn = state.draw_pile[:3]
        state.draw_pile = state.draw_pile[3:]
        state.hand.extend(drawn)


@_register_boss("The Fish")
class TheFishBoss(BossBlindHandler):
    """Cards drawn face down after each hand played (hidden info)."""

    name = "The Fish"


# ======================================================================
# Economy Bosses
# ======================================================================


@_register_boss("The Ox")
class TheOxBoss(BossBlindHandler):
    """Playing most played hand type sets money to $0."""

    name = "The Ox"

    def on_hand_played(self, state: GameState) -> None:
        if state.hand_play_counts:
            most_played = max(
                state.hand_play_counts,
                key=state.hand_play_counts.get,  # type: ignore[arg-type]
            )
            if state.active_boss_effect == most_played:
                state.money = 0


# ======================================================================
# Special Effect Bosses
# ======================================================================


@_register_boss("The Arm")
class TheArmBoss(BossBlindHandler):
    """Decreases level of played hand type by 1."""

    name = "The Arm"

    def on_hand_played(self, state: GameState) -> None:
        pass


@_register_boss("The House")
class TheHouseBoss(BossBlindHandler):
    """All cards dealt face down (hidden — CV pipeline concern)."""

    name = "The House"


@_register_boss("The Wheel")
class TheWheelBoss(BossBlindHandler):
    """1/7 cards are drawn face down."""

    name = "The Wheel"


@_register_boss("The Mark")
class TheMarkBoss(BossBlindHandler):
    """All face cards drawn face down."""

    name = "The Mark"


@_register_boss("Cerulean Bell")
class CeruleanBellBoss(BossBlindHandler):
    """1 card is forced selected each hand."""

    name = "Cerulean Bell"


@_register_boss("Amber Acorn")
class AmberAcornBoss(BossBlindHandler):
    """Jokers are rearranged (randomized) at start."""

    name = "Amber Acorn"

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        random.shuffle(state.jokers)


@_register_boss("Verdant Leaf")
class VerdantLeafBoss(BossBlindHandler):
    """All cards are debuffed until 1 Joker is sold."""

    name = "Verdant Leaf"

    def debuff_cards(self, state: GameState) -> None:
        for card in state.hand:
            card.is_debuffed = True

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        for card in state.hand + state.full_deck:
            card.is_debuffed = False


@_register_boss("Crimson Heart")
class CrimsonHeartBoss(BossBlindHandler):
    """1 random Joker is disabled each hand."""

    name = "Crimson Heart"

    def on_hand_played(self, state: GameState) -> None:
        if state.jokers:
            victim = random.choice(state.jokers)
            victim.is_debuffed = True
