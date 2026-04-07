"""JokerHandler base class, handler registry, and all Joker implementations.

Every Joker in Balatro is implemented as a subclass of JokerHandler. Each
method corresponds to a specific activation phase in the scoring pipeline
or game lifecycle. The base class provides no-op defaults so that concrete
handlers only need to override the methods relevant to their effect.

The handler registry (``JOKER_HANDLERS``, ``register_joker``,
``create_joker_handler``) lives in this module alongside the base class
to eliminate the circular dependency that previously existed between
``jokers.py`` and ``joker_registry.py``.  See
AUDIT_REMEDIATION_GUIDE.md § "Circular Dependencies in the Joker
Resolution Chain".
"""

from __future__ import annotations

import random
from typing import Any

from balatro.engine.events import EventBus
from balatro.engine.hand_evaluator import HandEvaluation, hand_contains
from balatro.engine.constants import RANK_CHIP_VALUES
from balatro.engine.models import (
    Card,
    Enhancement,
    GameState,
    HandType,
    JokerCard,
    JokerRarity,
    Rank,
    RANK_ORDER,
    Seal,
    Suit,
)


# ======================================================================
# Handler registry — formerly in joker_registry.py
# ======================================================================

JOKER_HANDLERS: dict[str, type[Any]] = {}


def register_joker(name: str) -> Any:
    """Decorator to register a JokerHandler class."""

    def wrapper(cls: type[Any]) -> type[Any]:
        JOKER_HANDLERS[name] = cls
        return cls

    return wrapper


class JokerHandler:
    """Base class for all Joker effect handlers.

    Subclasses override the activation methods that apply to their effect.
    All methods default to no-op so handlers only implement what they need.
    """

    def __init__(
        self,
        joker_card: JokerCard,
        state: GameState,
        event_bus: EventBus,
    ) -> None:
        self.joker = joker_card
        self.state = state
        self.events = event_bus

    # ------------------------------------------------------------------
    # Scoring-pipeline hooks
    # ------------------------------------------------------------------

    def on_played(
        self,
        evaluation: HandEvaluation,
        chips: float,
        mult: float,
    ) -> tuple[float, float]:
        """Called in Stage 1: before card scoring."""
        return chips, mult

    def on_scored(
        self,
        card: Card,
        evaluation: HandEvaluation,
        chips: float,
        mult: float,
    ) -> tuple[float, float]:
        """Called in Stage 2e: per scoring card."""
        return chips, mult

    def on_held(
        self,
        card: Card,
        evaluation: HandEvaluation,
        chips: float,
        mult: float,
    ) -> tuple[float, float]:
        """Called in Stage 3: per held card."""
        return chips, mult

    def independent(
        self,
        evaluation: HandEvaluation,
        chips: float,
        mult: float,
    ) -> tuple[float, float]:
        """Called in Stage 4: after all cards scored."""
        return chips, mult

    # ------------------------------------------------------------------
    # Retrigger hook
    # ------------------------------------------------------------------

    def retrigger_count(
        self,
        card: Card,
        evaluation: HandEvaluation,
        *,
        is_played: bool,
    ) -> int:
        """Return additional retrigger count for *card*. Default 0."""
        return 0

    # ------------------------------------------------------------------
    # Game-lifecycle hooks
    # ------------------------------------------------------------------

    def on_discard(self, cards: list[Card]) -> None:
        """Called when cards are discarded."""

    def on_round_end(self) -> None:
        """Called at end of round."""

    def on_blind_select(self) -> None:
        """Called during blind selection."""

    def on_shop_enter(self) -> None:
        """Called when entering shop."""


def create_joker_handler(
    joker_card: JokerCard,
    state: GameState,
    event_bus: EventBus,
) -> JokerHandler:
    """Instantiate the correct handler for a Joker card.

    Falls back to a no-op ``JokerHandler`` if no handler is registered
    for the given Joker name.
    """
    handler_cls = JOKER_HANDLERS.get(joker_card.name)
    if handler_cls is None:
        return JokerHandler(joker_card, state, event_bus)
    return handler_cls(joker_card, state, event_bus)


# ======================================================================
# CATEGORY 1: Flat Chip/Mult Jokers
# ======================================================================


@register_joker("Joker")
class BaseJoker(JokerHandler):
    """+4 Mult."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + 4


@register_joker("Half Joker")
class HalfJoker(JokerHandler):
    """+20 Mult if played hand contains 3 or fewer cards."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if len(evaluation.all_played_cards) <= 3:
            return chips, mult + 20
        return chips, mult


@register_joker("Banner")
class BannerJoker(JokerHandler):
    """+30 Chips for each remaining discard."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips + 30 * self.state.discards_remaining, mult


@register_joker("Mystic Summit")
class MysticSummitJoker(JokerHandler):
    """+15 Mult when 0 discards remaining."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if self.state.discards_remaining == 0:
            return chips, mult + 15
        return chips, mult


@register_joker("Misprint")
class MisprintJoker(JokerHandler):
    """+0 to +23 Mult (random)."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + random.randint(0, 23)


@register_joker("Abstract Joker")
class AbstractJoker(JokerHandler):
    """+3 Mult for each Joker card owned."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + 3 * len(self.state.jokers)


@register_joker("Gros Michel")
class GrosMichelJoker(JokerHandler):
    """+15 Mult. 1 in 6 chance to be destroyed at end of round."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + 15

    def on_round_end(self) -> None:
        if random.random() < 1 / 6:
            self.state.jokers = [j for j in self.state.jokers if j.id != self.joker.id]


@register_joker("Blue Joker")
class BlueJoker(JokerHandler):
    """+2 Chips per remaining card in deck."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips + 2 * len(self.state.draw_pile), mult


@register_joker("Supernova")
class SupernovaJoker(JokerHandler):
    """+Mult equal to number of times this poker hand has been played."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        count = self.state.hand_play_counts.get(evaluation.hand_type.name, 0)
        return chips, mult + count


@register_joker("Erosion")
class ErosionJoker(JokerHandler):
    """+4 Mult for each card below starting deck size in full deck."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        current = len(self.state.full_deck)
        deficit = max(0, self.state.starting_deck_size - current)
        return chips, mult + 4 * deficit


@register_joker("Swashbuckler")
class SwashbucklerJoker(JokerHandler):
    """Adds sell value of all other owned Jokers to Mult."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        total_sell = sum(
            j.sell_value for j in self.state.jokers if j.id != self.joker.id
        )
        return chips, mult + max(1, total_sell)


@register_joker("Stuntman")
class StuntmanJoker(JokerHandler):
    """+250 Chips, -2 hand size (hand size handled externally)."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips + 250, mult


@register_joker("Cavendish")
class CavendishJoker(JokerHandler):
    """x3 Mult. 1 in 1000 chance to be destroyed at end of round."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * 3

    def on_round_end(self) -> None:
        if random.random() < 1 / 1000:
            self.state.jokers = [j for j in self.state.jokers if j.id != self.joker.id]


@register_joker("Acrobat")
class AcrobatJoker(JokerHandler):
    """x3 Mult on final hand of round."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if self.state.hands_remaining == 0:
            return chips, mult * 3
        return chips, mult


@register_joker("Fortune Teller")
class FortuneTellerJoker(JokerHandler):
    """+1 Mult per Tarot card used this run. Uses internal_value."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + self.joker.internal_value


# ======================================================================
# CATEGORY 2: Scaling Jokers
# ======================================================================


@register_joker("Ice Cream")
class IceCreamJoker(JokerHandler):
    """+100 Chips, loses 5 per hand played."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 100.0

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips + self.joker.internal_value, mult

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        self.joker.internal_value = max(0, self.joker.internal_value - 5)
        return chips, mult


@register_joker("Runner")
class RunnerJoker(JokerHandler):
    """Gains +15 Chips if hand contains a Straight (cumulative)."""

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if hand_contains(evaluation.hand_type, HandType.STRAIGHT):
            self.joker.internal_value += 15
        return chips, mult

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips + self.joker.internal_value, mult


@register_joker("Wee Joker")
class WeeJoker(JokerHandler):
    """Gains +8 Chips when each played 2 is scored."""

    def on_scored(
        self,
        card: Card,
        evaluation: HandEvaluation,
        chips: float,
        mult: float,
    ) -> tuple[float, float]:
        if card.rank == Rank.TWO:
            self.joker.internal_value += 8
        return chips, mult

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips + self.joker.internal_value, mult


@register_joker("Green Joker")
class GreenJoker(JokerHandler):
    """+1 Mult per hand played, -1 Mult per discard."""

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        self.joker.internal_value += 1
        return chips, mult

    def on_discard(self, cards: list[Card]) -> None:
        self.joker.internal_value = max(0, self.joker.internal_value - 1)

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + self.joker.internal_value


@register_joker("Red Card")
class RedCardJoker(JokerHandler):
    """+3 Mult per blind skipped (cumulative)."""

    def on_blind_select(self) -> None:
        self.joker.internal_value += 3

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + self.joker.internal_value


@register_joker("Obelisk")
class ObeliskJoker(JokerHandler):
    """x1 Mult, +0.2 per consecutive hand NOT the most played type."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        most = self._get_most_played()
        if most is not None and evaluation.hand_type.name != most:
            self.joker.internal_value += 0.2
        else:
            self.joker.internal_value = 1.0
        return chips, mult

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value

    def _get_most_played(self) -> str | None:
        counts = self.state.hand_play_counts
        if not counts:
            return None
        return max(counts, key=lambda k: counts[k])


@register_joker("Ride the Bus")
class RideTheBusJoker(JokerHandler):
    """+1 Mult per consecutive hand without a scoring face card."""

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        has_face = any(c.is_face_card for c in evaluation.scoring_cards)
        if has_face:
            self.joker.internal_value = 0
        else:
            self.joker.internal_value += 1
        return chips, mult

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + self.joker.internal_value


@register_joker("Constellation")
class ConstellationJoker(JokerHandler):
    """x1.0 Mult, +0.1 per Planet card used."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Vampire")
class VampireJoker(JokerHandler):
    """x1.0 Mult, +0.1 per enhanced card scored (removes enhancement)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def on_scored(
        self,
        card: Card,
        evaluation: HandEvaluation,
        chips: float,
        mult: float,
    ) -> tuple[float, float]:
        if card.enhancement != Enhancement.NONE:
            self.joker.internal_value += 0.1
            card.enhancement = Enhancement.NONE
        return chips, mult

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Hologram")
class HologramJoker(JokerHandler):
    """x1.0 Mult, +0.25 per card added to deck."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Loyalty Card")
class LoyaltyCardJoker(JokerHandler):
    """x4 Mult every 6 hands played."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 6

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        self.joker.internal_value -= 1
        return chips, mult

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if self.joker.internal_value <= 0:
            self.joker.internal_value = 6
            return chips, mult * 4
        return chips, mult


@register_joker("Flash Card")
class FlashCardJoker(JokerHandler):
    """+2 Mult per shop reroll (cumulative)."""

    def on_shop_enter(self) -> None:
        pass

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + self.joker.internal_value


@register_joker("Square Joker")
class SquareJoker(JokerHandler):
    """Gains +4 Chips if played hand has exactly 4 cards (cumulative)."""

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if len(evaluation.all_played_cards) == 4:
            self.joker.internal_value += 4
        return chips, mult

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips + self.joker.internal_value, mult


@register_joker("Spare Trousers")
class SpareTrousersJoker(JokerHandler):
    """Gains +2 Mult if hand contains Two Pair (cumulative)."""

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if hand_contains(evaluation.hand_type, HandType.TWO_PAIR):
            self.joker.internal_value += 2
        return chips, mult

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + self.joker.internal_value


@register_joker("Popcorn")
class PopcornJoker(JokerHandler):
    """+20 Mult, -4 Mult per round played."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 20

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + self.joker.internal_value

    def on_round_end(self) -> None:
        self.joker.internal_value = max(0, self.joker.internal_value - 4)
        if self.joker.internal_value <= 0:
            self.state.jokers = [j for j in self.state.jokers if j.id != self.joker.id]


@register_joker("Castle")
class CastleJoker(JokerHandler):
    """Gains +3 Chips per discarded card of the current suit (cumulative).

    Suit changes every round. Uses internal_value for chips,
    and activation_phase field to store current suit index.
    """

    def on_discard(self, cards: list[Card]) -> None:
        target_suit_idx = int(self.joker.activation_phase) if self.joker.activation_phase.isdigit() else 0
        target_suit = list(Suit)[target_suit_idx % len(Suit)]
        count = sum(1 for c in cards if c.suit == target_suit)
        self.joker.internal_value += 3 * count

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips + self.joker.internal_value, mult

    def on_round_end(self) -> None:
        current = int(self.joker.activation_phase) if self.joker.activation_phase.isdigit() else 0
        self.joker.activation_phase = str((current + 1) % len(Suit))


@register_joker("Ceremonial Dagger")
class CeremonialDaggerJoker(JokerHandler):
    """On blind select, destroy Joker to the right and add 2x sell value to Mult."""

    def on_blind_select(self) -> None:
        idx = next(
            (i for i, j in enumerate(self.state.jokers) if j.id == self.joker.id),
            -1,
        )
        if idx >= 0 and idx + 1 < len(self.state.jokers):
            target = self.state.jokers[idx + 1]
            self.joker.internal_value += target.sell_value * 2
            self.state.jokers = [j for j in self.state.jokers if j.id != target.id]

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult + self.joker.internal_value


# ======================================================================
# Helper
# ======================================================================


def _matches_suit(card: Card, target: Suit) -> bool:
    """True if card's suit matches target OR card has Wild enhancement."""
    return card.suit == target or card.enhancement == Enhancement.WILD


_EVEN_RANKS = frozenset({Rank.TWO, Rank.FOUR, Rank.SIX, Rank.EIGHT, Rank.TEN})
_ODD_RANKS = frozenset({Rank.ACE, Rank.THREE, Rank.FIVE, Rank.SEVEN, Rank.NINE})
_FIBONACCI_RANKS = frozenset({
    Rank.ACE, Rank.TWO, Rank.THREE, Rank.FIVE, Rank.EIGHT,
})


# ======================================================================
# Parameterized base classes — data-driven archetypes
# ======================================================================
#
# Each class encapsulates a repeated mechanical pattern.  The registry
# factory instantiates them with the correct arguments parsed from the
# Joker data, eliminating redundant class definitions.
#
# See AUDIT_REMEDIATION_GUIDE.md § "Abstraction of Repeated Joker
# Entity Logic".


class SuitMultJoker(JokerHandler):
    """Per-scored-card flat Mult bonus if card matches *target_suit*.

    Replaces: GreedyJoker, LustyJoker, WrathfulJoker, GluttonousJoker,
    OnyxAgateJoker.
    """

    target_suit: Suit
    bonus: float

    def __init_subclass__(
        cls,
        target_suit: Suit = Suit.SPADES,
        bonus: float = 0,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls.target_suit = target_suit
        cls.bonus = bonus

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if _matches_suit(card, self.target_suit):
            return chips, mult + self.bonus
        return chips, mult


class SuitChipJoker(JokerHandler):
    """Per-scored-card flat Chip bonus if card matches *target_suit*.

    Replaces: ArrowheadJoker.
    """

    target_suit: Suit
    bonus: float

    def __init_subclass__(
        cls,
        target_suit: Suit = Suit.SPADES,
        bonus: float = 0,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls.target_suit = target_suit
        cls.bonus = bonus

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if _matches_suit(card, self.target_suit):
            return chips + self.bonus, mult
        return chips, mult


class HandTypeMultJoker(JokerHandler):
    """Independent flat Mult bonus if hand contains *target_hand*.

    Replaces: JollyJoker, ZanyJoker, MadJoker, CrazyJoker, DrollJoker.
    """

    target_hand: HandType
    bonus: float

    def __init_subclass__(
        cls,
        target_hand: HandType = HandType.HIGH_CARD,
        bonus: float = 0,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls.target_hand = target_hand
        cls.bonus = bonus

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if hand_contains(evaluation.hand_type, self.target_hand):
            return chips, mult + self.bonus
        return chips, mult


class HandTypeChipJoker(JokerHandler):
    """Independent flat Chip bonus if hand contains *target_hand*.

    Replaces: SlyJoker, WilyJoker, CleverJoker, DeviousJoker,
    CraftyJoker.
    """

    target_hand: HandType
    bonus: float

    def __init_subclass__(
        cls,
        target_hand: HandType = HandType.HIGH_CARD,
        bonus: float = 0,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls.target_hand = target_hand
        cls.bonus = bonus

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if hand_contains(evaluation.hand_type, self.target_hand):
            return chips + self.bonus, mult
        return chips, mult


class HandTypeXMultJoker(JokerHandler):
    """Independent multiplicative Mult if hand contains *target_hand*.

    Replaces: TheDuoJoker, TheTrioJoker, TheFamilyJoker,
    TheOrderJoker, TheTribeJoker.
    """

    target_hand: HandType
    multiplier: float

    def __init_subclass__(
        cls,
        target_hand: HandType = HandType.HIGH_CARD,
        multiplier: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls.target_hand = target_hand
        cls.multiplier = multiplier

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if hand_contains(evaluation.hand_type, self.target_hand):
            return chips, mult * self.multiplier
        return chips, mult


# ── Data-driven registrations using parameterized bases ──


@register_joker("Greedy Joker")
class GreedyJoker(SuitMultJoker, target_suit=Suit.DIAMONDS, bonus=3):
    """+3 Mult per scored Diamond card."""


@register_joker("Lusty Joker")
class LustyJoker(SuitMultJoker, target_suit=Suit.HEARTS, bonus=3):
    """+3 Mult per scored Heart card."""


@register_joker("Wrathful Joker")
class WrathfulJoker(SuitMultJoker, target_suit=Suit.SPADES, bonus=3):
    """+3 Mult per scored Spade card."""


@register_joker("Gluttonous Joker")
class GluttonousJoker(SuitMultJoker, target_suit=Suit.CLUBS, bonus=3):
    """+3 Mult per scored Club card."""


@register_joker("Onyx Agate")
class OnyxAgateJoker(SuitMultJoker, target_suit=Suit.CLUBS, bonus=7):
    """+7 Mult per scored Club card."""


@register_joker("Arrowhead")
class ArrowheadJoker(SuitChipJoker, target_suit=Suit.SPADES, bonus=50):
    """+50 Chips per scored Spade card."""


@register_joker("Jolly Joker")
class JollyJoker(HandTypeMultJoker, target_hand=HandType.PAIR, bonus=8):
    """+8 Mult if hand contains a Pair."""


@register_joker("Zany Joker")
class ZanyJoker(
    HandTypeMultJoker, target_hand=HandType.THREE_OF_A_KIND, bonus=12,
):
    """+12 Mult if hand contains Three of a Kind."""


@register_joker("Mad Joker")
class MadJoker(HandTypeMultJoker, target_hand=HandType.TWO_PAIR, bonus=10):
    """+10 Mult if hand contains Two Pair."""


@register_joker("Crazy Joker")
class CrazyJoker(
    HandTypeMultJoker, target_hand=HandType.STRAIGHT, bonus=12,
):
    """+12 Mult if hand contains a Straight."""


@register_joker("Droll Joker")
class DrollJoker(HandTypeMultJoker, target_hand=HandType.FLUSH, bonus=10):
    """+10 Mult if hand contains a Flush."""


@register_joker("Sly Joker")
class SlyJoker(HandTypeChipJoker, target_hand=HandType.PAIR, bonus=50):
    """+50 Chips if hand contains a Pair."""


@register_joker("Wily Joker")
class WilyJoker(
    HandTypeChipJoker, target_hand=HandType.THREE_OF_A_KIND, bonus=100,
):
    """+100 Chips if hand contains Three of a Kind."""


@register_joker("Clever Joker")
class CleverJoker(
    HandTypeChipJoker, target_hand=HandType.TWO_PAIR, bonus=80,
):
    """+80 Chips if hand contains Two Pair."""


@register_joker("Devious Joker")
class DeviousJoker(
    HandTypeChipJoker, target_hand=HandType.STRAIGHT, bonus=100,
):
    """+100 Chips if hand contains a Straight."""


@register_joker("Crafty Joker")
class CraftyJoker(HandTypeChipJoker, target_hand=HandType.FLUSH, bonus=80):
    """+80 Chips if hand contains a Flush."""


@register_joker("The Duo")
class TheDuoJoker(
    HandTypeXMultJoker, target_hand=HandType.PAIR, multiplier=2,
):
    """x2 Mult if hand contains a Pair."""


@register_joker("The Trio")
class TheTrioJoker(
    HandTypeXMultJoker, target_hand=HandType.THREE_OF_A_KIND, multiplier=3,
):
    """x3 Mult if hand contains Three of a Kind."""


@register_joker("The Family")
class TheFamilyJoker(
    HandTypeXMultJoker, target_hand=HandType.FOUR_OF_A_KIND, multiplier=4,
):
    """x4 Mult if hand contains Four of a Kind."""


@register_joker("The Order")
class TheOrderJoker(
    HandTypeXMultJoker, target_hand=HandType.STRAIGHT, multiplier=3,
):
    """x3 Mult if hand contains a Straight."""


@register_joker("The Tribe")
class TheTribeJoker(
    HandTypeXMultJoker, target_hand=HandType.FLUSH, multiplier=2,
):
    """x2 Mult if hand contains a Flush."""


# ======================================================================
# CATEGORY 3: Multiplicative Jokers
# ======================================================================


@register_joker("Blackboard")
class BlackboardJoker(JokerHandler):
    """x3 Mult if all cards held in hand are Spades or Clubs."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        held = [c for c in self.state.hand
                if c not in evaluation.all_played_cards]
        if held and all(c.suit in (Suit.SPADES, Suit.CLUBS) for c in held):
            return chips, mult * 3
        return chips, mult


@register_joker("Steel Joker")
class SteelJoker(JokerHandler):
    """x(1 + 0.2 * steel_count) Mult based on Steel cards in full deck."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        steel_count = sum(
            1 for c in self.state.full_deck
            if c.enhancement == Enhancement.STEEL
        )
        x = 1.0 + 0.2 * steel_count
        return chips, mult * x


@register_joker("Glass Joker")
class GlassJoker(JokerHandler):
    """x Mult that gains x0.75 per Glass card destroyed."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Stone Joker")
class StoneJoker(JokerHandler):
    """+25 Chips per Stone card in full deck."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        stone_count = sum(
            1 for c in self.state.full_deck
            if c.enhancement == Enhancement.STONE
        )
        return chips + 25 * stone_count, mult


@register_joker("Joker Stencil")
class JokerStencilJoker(JokerHandler):
    """x1 Mult for each empty Joker slot (Joker Stencil itself included)."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        empty = self.state.max_joker_slots - len(self.state.jokers)
        x = max(1, empty)
        return chips, mult * x


@register_joker("Seeing Double")
class SeeingDoubleJoker(JokerHandler):
    """x2 Mult if scoring cards include a Club and a card of another suit."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        has_club = any(
            _matches_suit(c, Suit.CLUBS) for c in evaluation.scoring_cards
        )
        has_other = any(
            not _matches_suit(c, Suit.CLUBS) for c in evaluation.scoring_cards
        )
        if has_club and has_other:
            return chips, mult * 2
        return chips, mult


@register_joker("Flower Pot")
class FlowerPotJoker(JokerHandler):
    """x3 Mult if scoring cards contain all four suits."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        suits_present: set[Suit] = set()
        for c in evaluation.scoring_cards:
            if c.enhancement == Enhancement.WILD:
                suits_present.update(Suit)
            else:
                suits_present.add(c.suit)
        if len(suits_present) >= 4:
            return chips, mult * 3
        return chips, mult


@register_joker("Card Sharp")
class CardSharpJoker(JokerHandler):
    """x3 Mult if this poker hand type was already played this round."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._hands_this_round: set[str] = set()
        self._active = False

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        name = evaluation.hand_type.name
        self._active = name in self._hands_this_round
        self._hands_this_round.add(name)
        return chips, mult

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if self._active:
            return chips, mult * 3
        return chips, mult

    def on_round_end(self) -> None:
        self._hands_this_round.clear()
        self._active = False


@register_joker("Madness")
class MadnessJoker(JokerHandler):
    """On Small/Big Blind select, gain x0.5 Mult and destroy a random Joker."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def on_blind_select(self) -> None:
        self.joker.internal_value += 0.5
        others = [j for j in self.state.jokers if j.id != self.joker.id]
        if others:
            victim = random.choice(others)
            self.state.jokers = [j for j in self.state.jokers if j.id != victim.id]

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Campfire")
class CampfireJoker(JokerHandler):
    """x Mult that gains x0.25 per card sold, resets on Boss Blind defeat."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Ramen")
class RamenJoker(JokerHandler):
    """x2 Mult, loses x0.01 per card discarded. Destroys itself at x1."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 2.0

    def on_discard(self, cards: list[Card]) -> None:
        self.joker.internal_value -= 0.01 * len(cards)
        if self.joker.internal_value <= 1.0:
            self.state.jokers = [
                j for j in self.state.jokers if j.id != self.joker.id
            ]

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Hit the Road")
class HitTheRoadJoker(JokerHandler):
    """x Mult that gains x0.5 per Jack discarded this round."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def on_discard(self, cards: list[Card]) -> None:
        jack_count = sum(1 for c in cards if c.rank == Rank.JACK)
        self.joker.internal_value += 0.5 * jack_count

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value

    def on_round_end(self) -> None:
        self.joker.internal_value = 1.0


@register_joker("Lucky Cat")
class LuckyCatJoker(JokerHandler):
    """x Mult that gains x0.25 per Lucky card trigger."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Throwback")
class ThrowbackJoker(JokerHandler):
    """x Mult that gains x0.25 per Blind skipped this run."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Driver's License")
class DriversLicenseJoker(JokerHandler):
    """x3 Mult if 16 or more Enhanced cards in full deck."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        enhanced = sum(
            1 for c in self.state.full_deck
            if c.enhancement != Enhancement.NONE
        )
        if enhanced >= 16:
            return chips, mult * 3
        return chips, mult


@register_joker("Canio")
class CanioJoker(JokerHandler):
    """x Mult that gains x1 when a face card is destroyed (Legendary)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


@register_joker("Yorick")
class YorickJoker(JokerHandler):
    """x Mult that gains x1 every 23 cards discarded (Legendary).

    activation_phase stores the discard counter (cards until next trigger).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1.0
        if not self.joker.activation_phase.isdigit():
            self.joker.activation_phase = "23"

    def on_discard(self, cards: list[Card]) -> None:
        counter = int(self.joker.activation_phase)
        counter -= len(cards)
        while counter <= 0:
            self.joker.internal_value += 1.0
            counter += 23
        self.joker.activation_phase = str(counter)

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult * self.joker.internal_value


# ======================================================================
# CATEGORY 4: Per-Card Jokers
# ======================================================================


@register_joker("Fibonacci")
class FibonacciJoker(JokerHandler):
    """+8 Mult if scored card is Ace, 2, 3, 5, or 8."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.rank in _FIBONACCI_RANKS:
            return chips, mult + 8
        return chips, mult


@register_joker("Scary Face")
class ScaryFaceJoker(JokerHandler):
    """+30 Chips per scored face card."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.is_face_card:
            return chips + 30, mult
        return chips, mult


@register_joker("Scholar")
class ScholarJoker(JokerHandler):
    """+20 Chips and +4 Mult per scored Ace."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.rank == Rank.ACE:
            return chips + 20, mult + 4
        return chips, mult


@register_joker("Even Steven")
class EvenStevenJoker(JokerHandler):
    """+4 Mult per scored card with even rank (10, 8, 6, 4, 2)."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.rank in _EVEN_RANKS:
            return chips, mult + 4
        return chips, mult


@register_joker("Odd Todd")
class OddToddJoker(JokerHandler):
    """+31 Chips per scored card with odd rank (A, 9, 7, 5, 3)."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.rank in _ODD_RANKS:
            return chips + 31, mult
        return chips, mult


@register_joker("Smiley Face")
class SmileyFaceJoker(JokerHandler):
    """+5 Mult per scored face card."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.is_face_card:
            return chips, mult + 5
        return chips, mult


@register_joker("Photograph")
class PhotographJoker(JokerHandler):
    """x2 Mult on the first face card scored each hand."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._face_seen = False

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        self._face_seen = False
        return chips, mult

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.is_face_card and not self._face_seen:
            self._face_seen = True
            return chips, mult * 2
        return chips, mult


@register_joker("Baron")
class BaronJoker(JokerHandler):
    """x1.5 Mult per King held in hand."""

    def on_held(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.rank == Rank.KING:
            return chips, mult * 1.5
        return chips, mult


@register_joker("Raised Fist")
class RaisedFistJoker(JokerHandler):
    """Adds double the chip value of the lowest-ranked held card as Mult."""

    def on_held(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        held = [c for c in self.state.hand
                if c not in evaluation.all_played_cards]
        if not held:
            return chips, mult
        lowest = min(held, key=lambda c: RANK_ORDER[c.rank])
        if card is lowest or (card.rank == lowest.rank
                              and card.suit == lowest.suit):
            chip_val = RANK_CHIP_VALUES[card.rank.value]
            return chips, mult + 2 * chip_val
        return chips, mult


@register_joker("Triboulet")
class TribouletJoker(JokerHandler):
    """x2 Mult per scored King or Queen (Legendary)."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.rank in (Rank.KING, Rank.QUEEN):
            return chips, mult * 2
        return chips, mult


@register_joker("Bloodstone")
class BloodstoneJoker(JokerHandler):
    """1 in 2 chance for scored Heart cards to give x1.5 Mult."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if _matches_suit(card, Suit.HEARTS) and random.random() < 0.5:
            return chips, mult * 1.5
        return chips, mult


@register_joker("Hiker")
class HikerJoker(JokerHandler):
    """Every scored card permanently gains +5 Chips."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        card.base_chips += 5
        return chips, mult


@register_joker("Walkie Talkie")
class WalkieTalkieJoker(JokerHandler):
    """+10 Chips and +4 Mult per scored 10 or 4."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.rank in (Rank.TEN, Rank.FOUR):
            return chips + 10, mult + 4
        return chips, mult


@register_joker("Shoot the Moon")
class ShootTheMoonJoker(JokerHandler):
    """+13 Mult per Queen held in hand."""

    def on_held(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.rank == Rank.QUEEN:
            return chips, mult + 13
        return chips, mult


@register_joker("Ancient Joker")
class AncientJoker(JokerHandler):
    """x1.5 Mult per scored card of the target suit. Suit changes each round.

    Uses activation_phase to store current suit index.
    """

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        idx = int(self.joker.activation_phase) if self.joker.activation_phase.isdigit() else 0
        target = list(Suit)[idx % len(Suit)]
        if _matches_suit(card, target):
            return chips, mult * 1.5
        return chips, mult

    def on_round_end(self) -> None:
        current = int(self.joker.activation_phase) if self.joker.activation_phase.isdigit() else 0
        self.joker.activation_phase = str((current + 1) % len(Suit))


@register_joker("The Idol")
class TheIdolJoker(JokerHandler):
    """x2 Mult per scored card matching target rank and suit.

    Target changes every round. Activation_phase stores 'rank_idx,suit_idx'.
    """

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        r_idx, s_idx = self._parse_target()
        ranks = list(Rank)
        suits = list(Suit)
        target_rank = ranks[r_idx % len(ranks)]
        target_suit = suits[s_idx % len(suits)]
        if card.rank == target_rank and _matches_suit(card, target_suit):
            return chips, mult * 2
        return chips, mult

    def on_round_end(self) -> None:
        r_idx, s_idx = self._parse_target()
        r_idx = (r_idx + 1) % len(Rank)
        if r_idx == 0:
            s_idx = (s_idx + 1) % len(Suit)
        self.joker.activation_phase = f"{r_idx},{s_idx}"

    def _parse_target(self) -> tuple[int, int]:
        parts = self.joker.activation_phase.split(",")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]), int(parts[1])
        return 0, 0


# ======================================================================
# CATEGORY 5: Economy Jokers
# ======================================================================


@register_joker("Delayed Gratification")
class DelayedGratificationJoker(JokerHandler):
    """Earn $2 per discard remaining if no discards used this round."""

    def on_round_end(self) -> None:
        self.state.money += 2 * self.state.discards_remaining


@register_joker("Business Card")
class BusinessCardJoker(JokerHandler):
    """Played face cards have 1 in 2 chance to give $2 when scored."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.is_face_card and random.random() < 0.5:
            self.state.money += 2
        return chips, mult


@register_joker("Rocket")
class RocketJoker(JokerHandler):
    """Earn $1 at end of round. Payout increases by $2 per Boss Blind defeated."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 1

    def on_round_end(self) -> None:
        self.state.money += int(self.joker.internal_value)


@register_joker("Golden Joker")
class GoldenJoker(JokerHandler):
    """Earn $4 at end of round."""

    def on_round_end(self) -> None:
        self.state.money += 4


@register_joker("Satellite")
class SatelliteJoker(JokerHandler):
    """Earn $1 per unique Planet card used this run at end of round."""

    def on_round_end(self) -> None:
        self.state.money += int(self.joker.internal_value)


@register_joker("To the Moon")
class ToTheMoonJoker(JokerHandler):
    """Earn extra $1 interest per $5 held at end of round."""

    def on_round_end(self) -> None:
        extra = max(0, self.state.money) // 5
        self.state.money += extra


@register_joker("Bull")
class BullJoker(JokerHandler):
    """+2 Chips per dollar held."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips + 2 * max(0, self.state.money), mult


@register_joker("Bootstraps")
class BootstrapsJoker(JokerHandler):
    """+2 Mult per $5 held."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        bonus = 2 * (max(0, self.state.money) // 5)
        return chips, mult + bonus


@register_joker("Egg")
class EggJoker(JokerHandler):
    """Gains $3 of sell value at end of round."""

    def on_round_end(self) -> None:
        self.joker.sell_value += 3


@register_joker("Cloud 9")
class Cloud9Joker(JokerHandler):
    """Earn $1 per 9 in full deck at end of round."""

    def on_round_end(self) -> None:
        nines = sum(1 for c in self.state.full_deck if c.rank == Rank.NINE)
        self.state.money += nines


@register_joker("Faceless Joker")
class FacelessJoker(JokerHandler):
    """Earn $5 if 3 or more face cards discarded at once."""

    def on_discard(self, cards: list[Card]) -> None:
        face_count = sum(1 for c in cards if c.is_face_card)
        if face_count >= 3:
            self.state.money += 5


@register_joker("Reserved Parking")
class ReservedParkingJoker(JokerHandler):
    """Each face card held in hand has 1 in 2 chance to give $1."""

    def on_held(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.is_face_card and random.random() < 0.5:
            self.state.money += 1
        return chips, mult


@register_joker("Mail-In Rebate")
class MailInRebateJoker(JokerHandler):
    """Earn $5 for each discarded card of target rank. Rank changes each round."""

    def on_discard(self, cards: list[Card]) -> None:
        idx = int(self.joker.activation_phase) if self.joker.activation_phase.isdigit() else 0
        ranks = list(Rank)
        target = ranks[idx % len(ranks)]
        count = sum(1 for c in cards if c.rank == target)
        self.state.money += 5 * count

    def on_round_end(self) -> None:
        current = int(self.joker.activation_phase) if self.joker.activation_phase.isdigit() else 0
        self.joker.activation_phase = str((current + 1) % len(Rank))


@register_joker("Golden Ticket")
class GoldenTicketJoker(JokerHandler):
    """Scored Gold cards earn $4."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.enhancement == Enhancement.GOLD:
            self.state.money += 4
        return chips, mult


@register_joker("Rough Gem")
class RoughGemJoker(JokerHandler):
    """Scored Diamond cards earn $1."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if _matches_suit(card, Suit.DIAMONDS):
            self.state.money += 1
        return chips, mult


@register_joker("Matador")
class MatadorJoker(JokerHandler):
    """Earn $8 if played hand triggers Boss Blind ability."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult


@register_joker("To Do List")
class ToDoListJoker(JokerHandler):
    """Earn $4 if poker hand matches the target. Target changes each round."""

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        idx = int(self.joker.activation_phase) if self.joker.activation_phase.isdigit() else 0
        hand_types = list(HandType)
        target = hand_types[idx % len(hand_types)]
        if evaluation.hand_type == target:
            self.state.money += 4
        return chips, mult

    def on_round_end(self) -> None:
        current = int(self.joker.activation_phase) if self.joker.activation_phase.isdigit() else 0
        self.joker.activation_phase = str((current + 1) % len(HandType))


@register_joker("Trading Card")
class TradingCardJoker(JokerHandler):
    """If first discard of round has only 1 card, destroy it and earn $3."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._first_discard_done = False

    def on_discard(self, cards: list[Card]) -> None:
        if not self._first_discard_done:
            self._first_discard_done = True
            if len(cards) == 1:
                self.state.money += 3

    def on_round_end(self) -> None:
        self._first_discard_done = False


@register_joker("Gift Card")
class GiftCardJoker(JokerHandler):
    """Add $1 sell value to every Joker and consumable at end of round."""

    def on_round_end(self) -> None:
        for j in self.state.jokers:
            j.sell_value += 1


@register_joker("Credit Card")
class CreditCardJoker(JokerHandler):
    """Go up to -$20 in debt. Passive rule — no scoring hook needed."""


@register_joker("Space Joker")
class SpaceJoker(JokerHandler):
    """1 in 4 chance to upgrade level of played poker hand."""

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if random.random() < 0.25:
            hl = self.state.hand_levels.get(evaluation.hand_type)
            if hl:
                hl.level += 1
        return chips, mult


# ======================================================================
# CATEGORY 6: Meta / Rule-Modifying Jokers
# ======================================================================


@register_joker("Pareidolia")
class PareidoliaJoker(JokerHandler):
    """All cards are considered face cards. Passive rule checked externally."""


@register_joker("Splash")
class SplashJoker(JokerHandler):
    """Every played card counts in scoring. Checked by scoring engine."""


@register_joker("Four Fingers")
class FourFingersJoker(JokerHandler):
    """Flushes and Straights can be made with 4 cards. Checked by evaluator."""


@register_joker("Shortcut")
class ShortcutJoker(JokerHandler):
    """Straights can have gaps of 1 rank. Checked by evaluator."""


@register_joker("Smeared Joker")
class SmearedJokerHandler(JokerHandler):
    """Hearts=Diamonds, Spades=Clubs for suit matching. Checked by evaluator."""


@register_joker("Midas Mask")
class MidasMaskJoker(JokerHandler):
    """All played face cards become Gold cards when scored."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        if card.is_face_card:
            card.enhancement = Enhancement.GOLD
        return chips, mult


@register_joker("Marble Joker")
class MarbleJoker(JokerHandler):
    """Adds one Stone card to deck when Blind is selected."""

    def on_blind_select(self) -> None:
        stone_card = Card(
            rank=Rank(random.randint(2, 14)),
            suit=random.choice(list(Suit)),
            enhancement=Enhancement.STONE,
        )
        self.state.full_deck.append(stone_card)
        self.state.draw_pile.append(stone_card)


@register_joker("DNA")
class DNAJoker(JokerHandler):
    """If first hand of round has only 1 card, copy it to deck and hand."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._first_hand_done = False

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if not self._first_hand_done:
            self._first_hand_done = True
            if len(evaluation.all_played_cards) == 1:
                original = evaluation.all_played_cards[0]
                copy = original.clone()
                self.state.full_deck.append(copy)
                self.state.hand.append(copy)
        return chips, mult

    def on_round_end(self) -> None:
        self._first_hand_done = False


@register_joker("Certificate")
class CertificateJoker(JokerHandler):
    """Add a random playing card with random seal at round start.

    Triggered externally when round begins.
    """

    def on_blind_select(self) -> None:
        card = Card(
            rank=Rank(random.randint(2, 14)),
            suit=random.choice(list(Suit)),
            seal=random.choice([s for s in Seal if s != Seal.NONE]),
        )
        self.state.hand.append(card)


@register_joker("Turtle Bean")
class TurtleBeanJoker(JokerHandler):
    """+5 hand size, reduces by 1 each round."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 5

    def on_round_end(self) -> None:
        self.joker.internal_value -= 1
        if self.joker.internal_value <= 0:
            self.state.jokers = [
                j for j in self.state.jokers if j.id != self.joker.id
            ]


@register_joker("Riff-Raff")
class RiffRaffJoker(JokerHandler):
    """When Blind is selected, create 2 random Common Jokers (if room)."""

    def on_blind_select(self) -> None:
        for _ in range(2):
            if len(self.state.jokers) < self.state.max_joker_slots:
                new_joker = JokerCard(
                    joker_id=0,
                    name="Joker",
                    description="+4 Mult",
                    rarity=JokerRarity.COMMON,
                    cost=2,
                )
                self.state.jokers.append(new_joker)


@register_joker("Burglar")
class BurglarJoker(JokerHandler):
    """When Blind is selected, gain +3 Hands and lose all discards."""

    def on_blind_select(self) -> None:
        self.state.hands_remaining += 3
        self.state.discards_remaining = 0


@register_joker("Juggler")
class JugglerJoker(JokerHandler):
    """+1 hand size. Passive rule checked externally."""


@register_joker("Drunkard")
class DrunkardJoker(JokerHandler):
    """+1 discard each round. Passive rule checked externally."""


@register_joker("Troubadour")
class TroubadourJoker(JokerHandler):
    """+2 hand size, -1 hand per round. Passive rule checked externally."""


@register_joker("Merry Andy")
class MerryAndyJoker(JokerHandler):
    """+3 discards each round, -1 hand size. Passive rule checked externally."""


@register_joker("Showman")
class ShowmanJoker(JokerHandler):
    """Joker/Tarot/Planet/Spectral cards may appear multiple times."""


@register_joker("Luchador")
class LuchadorJoker(JokerHandler):
    """Sell this card to disable the current Boss Blind."""


@register_joker("Diet Cola")
class DietColaJoker(JokerHandler):
    """Sell this card to create a free Double Tag."""


@register_joker("Mr. Bones")
class MrBonesJoker(JokerHandler):
    """Prevents death if chips >= 25% of target; self-destructs after saving."""


@register_joker("Invisible Joker")
class InvisibleJoker(JokerHandler):
    """After 2 rounds, sell to duplicate a random Joker."""

    def on_round_end(self) -> None:
        self.joker.internal_value += 1


@register_joker("Burnt Joker")
class BurntJoker(JokerHandler):
    """Upgrade level of first discarded poker hand each round."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._first_discard_done = False

    def on_discard(self, cards: list[Card]) -> None:
        if not self._first_discard_done:
            self._first_discard_done = True

    def on_round_end(self) -> None:
        self._first_discard_done = False


@register_joker("Vagabond")
class VagabondJoker(JokerHandler):
    """Create a Tarot card if hand is played with $4 or less."""

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult


@register_joker("Sixth Sense")
class SixthSenseJoker(JokerHandler):
    """If first hand is a single 6, destroy it and create Spectral card."""


@register_joker("Superposition")
class SuperpositionJoker(JokerHandler):
    """Create Tarot if hand has Ace and Straight."""


@register_joker("Séance")
class SeanceJoker(JokerHandler):
    """If poker hand is Straight Flush, create a random Spectral card."""


@register_joker("Hallucination")
class HallucinationJoker(JokerHandler):
    """1 in 2 chance to create Tarot when Booster Pack opened."""


@register_joker("Cartomancer")
class CartomancerJoker(JokerHandler):
    """Create Tarot card when Blind is selected."""


@register_joker("Astronomer")
class AstronomerJoker(JokerHandler):
    """All Planet cards and Celestial Packs in shop are free."""


@register_joker("Oops! All 6s")
class OopsAll6sJoker(JokerHandler):
    """Doubles all listed probabilities."""


@register_joker("8 Ball")
class EightBallJoker(JokerHandler):
    """1 in 4 chance for each scored 8 to create a Tarot card."""

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        return chips, mult


@register_joker("Chaos the Clown")
class ChaosTheClownJoker(JokerHandler):
    """1 free reroll per shop."""


@register_joker("Perkeo")
class PerkeoJoker(JokerHandler):
    """Creates Negative copy of 1 random consumable at end of shop (Legendary)."""


@register_joker("Chicot")
class ChicotJoker(JokerHandler):
    """Disables effect of every Boss Blind (Legendary)."""


@register_joker("Baseball Card")
class BaseballCardJoker(JokerHandler):
    """Uncommon Jokers each give x1.5 Mult."""

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        uncommon_count = sum(
            1 for j in self.state.jokers
            if j.rarity == JokerRarity.UNCOMMON and j.id != self.joker.id
        )
        for _ in range(uncommon_count):
            mult *= 1.5
        return chips, mult


# ======================================================================
# CATEGORY 6b: Retrigger Jokers
# ======================================================================


@register_joker("Mime")
class MimeJoker(JokerHandler):
    """Retrigger all held-in-hand card abilities."""

    def retrigger_count(
        self, card: Card, evaluation: HandEvaluation,
        *, is_played: bool,
    ) -> int:
        if not is_played:
            return 1
        return 0


@register_joker("Dusk")
class DuskJoker(JokerHandler):
    """Retrigger all played cards on the final hand of the round."""

    def retrigger_count(
        self, card: Card, evaluation: HandEvaluation,
        *, is_played: bool,
    ) -> int:
        if is_played and self.state.hands_remaining == 0:
            return 1
        return 0


@register_joker("Hack")
class HackJoker(JokerHandler):
    """Retrigger each played card with rank 2, 3, 4, or 5."""

    _HACK_RANKS = frozenset({Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE})

    def retrigger_count(
        self, card: Card, evaluation: HandEvaluation,
        *, is_played: bool,
    ) -> int:
        if is_played and card.rank in self._HACK_RANKS:
            return 1
        return 0


@register_joker("Seltzer")
class SeltzerJoker(JokerHandler):
    """Retrigger all played cards for the next 10 hands.

    Uses internal_value to count remaining hands.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 10

    def retrigger_count(
        self, card: Card, evaluation: HandEvaluation,
        *, is_played: bool,
    ) -> int:
        if is_played and self.joker.internal_value > 0:
            return 1
        return 0

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        if self.joker.internal_value > 0:
            self.joker.internal_value -= 1
        if self.joker.internal_value <= 0:
            self.state.jokers = [
                j for j in self.state.jokers if j.id != self.joker.id
            ]
        return chips, mult


@register_joker("Hanging Chad")
class HangingChadJoker(JokerHandler):
    """Retrigger the first scoring card 2 additional times."""

    def retrigger_count(
        self, card: Card, evaluation: HandEvaluation,
        *, is_played: bool,
    ) -> int:
        if is_played and evaluation.scoring_cards:
            if card is evaluation.scoring_cards[0]:
                return 2
        return 0


@register_joker("Sock and Buskin")
class SockAndBuskinJoker(JokerHandler):
    """Retrigger all played face cards."""

    def retrigger_count(
        self, card: Card, evaluation: HandEvaluation,
        *, is_played: bool,
    ) -> int:
        if is_played and card.is_face_card:
            return 1
        return 0


# ======================================================================
# CATEGORY 7: Blueprint and Brainstorm
# ======================================================================

_COPY_NAMES = frozenset({"Blueprint", "Brainstorm"})
_MAX_COPY_DEPTH = 10


def _resolve_copy_target(
    joker: JokerCard,
    state: GameState,
    event_bus: EventBus,
    visited: set[int] | None = None,
) -> JokerHandler | None:
    """Walk the copy chain and return a concrete (non-copy) handler, or None.

    Blueprint copies the Joker to its immediate right in ``state.jokers``.
    Brainstorm copies ``state.jokers[0]``.  If the target is itself another
    Blueprint or Brainstorm, resolution continues recursively.  A *visited*
    set of ``id(joker_card)`` values guards against infinite loops.
    """
    if visited is None:
        visited = set()
    if id(joker) in visited or len(visited) >= _MAX_COPY_DEPTH:
        return None
    visited.add(id(joker))

    if joker.name == "Blueprint":
        my_idx = _find_joker_index(joker, state)
        if my_idx is None or my_idx >= len(state.jokers) - 1:
            return None
        target_card = state.jokers[my_idx + 1]
    elif joker.name == "Brainstorm":
        if not state.jokers:
            return None
        target_card = state.jokers[0]
        if id(target_card) == id(joker):
            return None
    else:
        return create_joker_handler(joker, state, event_bus)

    if target_card.name in _COPY_NAMES:
        return _resolve_copy_target(target_card, state, event_bus, visited)

    return create_joker_handler(target_card, state, event_bus)


def _find_joker_index(joker: JokerCard, state: GameState) -> int | None:
    """Find the index of a JokerCard in state.jokers by identity."""
    for i, j in enumerate(state.jokers):
        if j is joker:
            return i
    return None


class _CopyJokerBase(JokerHandler):
    """Shared delegation logic for Blueprint and Brainstorm."""

    def _resolved(self) -> JokerHandler | None:
        return _resolve_copy_target(self.joker, self.state, self.events)

    def on_played(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        target = self._resolved()
        if target is None:
            return chips, mult
        return target.on_played(evaluation, chips, mult)

    def on_scored(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        target = self._resolved()
        if target is None:
            return chips, mult
        return target.on_scored(card, evaluation, chips, mult)

    def on_held(
        self, card: Card, evaluation: HandEvaluation,
        chips: float, mult: float,
    ) -> tuple[float, float]:
        target = self._resolved()
        if target is None:
            return chips, mult
        return target.on_held(card, evaluation, chips, mult)

    def independent(
        self, evaluation: HandEvaluation, chips: float, mult: float,
    ) -> tuple[float, float]:
        target = self._resolved()
        if target is None:
            return chips, mult
        return target.independent(evaluation, chips, mult)

    def retrigger_count(
        self, card: Card, evaluation: HandEvaluation,
        *, is_played: bool,
    ) -> int:
        target = self._resolved()
        if target is None:
            return 0
        return target.retrigger_count(card, evaluation, is_played=is_played)


@register_joker("Blueprint")
class BlueprintJoker(_CopyJokerBase):
    """Copies the ability of the Joker immediately to its right.

    Recursively resolves through Blueprint/Brainstorm chains.  Does nothing
    if it is the rightmost Joker or the chain cannot resolve.
    """


@register_joker("Brainstorm")
class BrainstormJoker(_CopyJokerBase):
    """Copies the ability of the leftmost Joker (``state.jokers[0]``).

    Does nothing if Brainstorm *is* the leftmost Joker.  Recursively
    resolves through Blueprint/Brainstorm chains.
    """
