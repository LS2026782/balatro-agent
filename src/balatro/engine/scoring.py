"""Full scoring pipeline with Joker activation sequence.

Implements the complete Balatro scoring activation sequence using a
**Chain of Responsibility** pattern.  Each discrete scoring phase is
encapsulated in a ``ScoringStage`` that mutates a shared
``ScoringContext``.  The ``ScoringEngine`` iterates through an
ordered list of stages, keeping the top-level ``score_hand`` method
to a clean loop.

Stage order (matching Balatro's activation sequence):
    0. BossBlindStage — apply boss blind modifications
    1. OnPlayedJokerStage — "On Played" Joker triggers (L→R)
    2. CardScoringStage — played-card scoring with retriggers
    3. HeldInHandStage — held-card Steel/Joker effects
    4. IndependentJokerStage — edition + independent Joker effects
    5. ConsumableScoringStage — Observatory voucher
    6. PlasmaDeckStage — Plasma Deck chips/mult averaging

See AUDIT_REMEDIATION_GUIDE.md § "The Monolithic Scoring Engine".
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from balatro.engine.events import EventBus, EventType
from balatro.engine.hand_evaluator import HandEvaluation
from balatro.engine.jokers import create_joker_handler
from balatro.engine.models import (
    Card,
    DeckType,
    Edition,
    Enhancement,
    GameState,
    HandType,
    JokerCard,
    Seal,
)


# ===================================================================
# Data carriers
# ===================================================================


class ScoringResult(BaseModel):
    """Result of the scoring pipeline with debug breakdown."""

    hand_type: HandType
    chips: float
    mult: float
    total_score: int
    scoring_cards: list[Card] = []


@dataclass
class ScoringContext:
    """Mutable payload threaded through every ``ScoringStage``.

    Each stage reads and writes ``chips`` / ``mult``.  The context
    also carries read-only references to game state, the hand
    evaluation, and the event bus so that stages can access everything
    they need without extra constructor arguments.
    """

    state: GameState
    evaluation: HandEvaluation
    events: EventBus

    chips: float = 0.0
    mult: float = 0.0
    scoring_cards: list[Card] = field(default_factory=list)


# ===================================================================
# Stage protocol
# ===================================================================


@runtime_checkable
class ScoringStage(Protocol):
    """Interface for a single stage in the scoring pipeline."""

    def apply(self, ctx: ScoringContext) -> None:
        """Mutate *ctx* in-place (chips, mult, scoring_cards)."""
        ...


# ===================================================================
# Concrete stages
# ===================================================================


class BossBlindStage:
    """Stage 0: Apply boss blind modifications to base chips/mult."""

    def apply(self, ctx: ScoringContext) -> None:
        hand_level = ctx.state.hand_levels.get(ctx.evaluation.hand_type)
        if hand_level is not None:
            base_chips = hand_level.current_chips
            base_mult = hand_level.current_mult
        else:
            from balatro.engine.constants import HAND_BASE_VALUES
            vals = HAND_BASE_VALUES.get(ctx.evaluation.hand_type.name)
            if vals is not None:
                base_chips, base_mult = vals[0], vals[1]
            else:
                base_chips, base_mult = 5, 1
        base_chips, base_mult = self._apply(base_chips, base_mult)
        ctx.chips += base_chips
        ctx.mult += base_mult

    @staticmethod
    def _apply(
        base_chips: int, base_mult: int,
    ) -> tuple[int, int]:
        return base_chips, base_mult


class OnPlayedJokerStage:
    """Stage 1: 'On Played' Joker triggers (left to right)."""

    def apply(self, ctx: ScoringContext) -> None:
        for joker in ctx.state.jokers:
            ctx.chips, ctx.mult = self._trigger(joker, ctx)

    @staticmethod
    def _trigger(
        joker: JokerCard,
        ctx: ScoringContext,
    ) -> tuple[float, float]:
        handler = create_joker_handler(joker, ctx.state, ctx.events)
        return handler.on_played(ctx.evaluation, ctx.chips, ctx.mult)


class CardScoringStage:
    """Stage 2: Score each played card (L→R) with retriggers."""

    def apply(self, ctx: ScoringContext) -> None:
        scoring_cards = ctx.evaluation.scoring_cards
        if _has_splash_joker(ctx.state):
            scoring_cards = ctx.evaluation.all_played_cards
        ctx.scoring_cards = scoring_cards

        for card in scoring_cards:
            _score_single_card(card, ctx)
            for _ in range(_count_retriggers(card, ctx, is_played=True)):
                _score_single_card(card, ctx)


class HeldInHandStage:
    """Stage 3: Score held-in-hand cards (Steel enhancement, Jokers)."""

    def apply(self, ctx: ScoringContext) -> None:
        played_ids = {id(c) for c in ctx.evaluation.all_played_cards}

        for card in ctx.state.hand:
            if id(card) in played_ids:
                continue
            self._score_held(card, ctx)
            for _ in range(
                _count_retriggers(card, ctx, is_played=False),
            ):
                self._score_held(card, ctx)

    @staticmethod
    def _score_held(card: Card, ctx: ScoringContext) -> None:
        if card.enhancement == Enhancement.STEEL:
            ctx.mult *= 1.5
        for joker in ctx.state.jokers:
            ctx.chips, ctx.mult = _apply_joker_on_held(joker, card, ctx)


class IndependentJokerStage:
    """Stage 4: Edition bonuses + independent Joker effects (L→R)."""

    def apply(self, ctx: ScoringContext) -> None:
        for joker in ctx.state.jokers:
            if joker.edition == Edition.FOIL:
                ctx.chips += 50
            ctx.chips, ctx.mult = self._independent(joker, ctx)
            if joker.edition == Edition.HOLOGRAPHIC:
                ctx.mult += 10
            if joker.edition == Edition.POLYCHROME:
                ctx.mult *= 1.5

    @staticmethod
    def _independent(
        joker: JokerCard,
        ctx: ScoringContext,
    ) -> tuple[float, float]:
        handler = create_joker_handler(joker, ctx.state, ctx.events)
        return handler.independent(ctx.evaluation, ctx.chips, ctx.mult)


class ConsumableScoringStage:
    """Stage 5: Observatory voucher effect."""

    def apply(self, ctx: ScoringContext) -> None:
        pass


class PlasmaDeckStage:
    """Stage 6: Plasma Deck averages chips and mult."""

    def apply(self, ctx: ScoringContext) -> None:
        if ctx.state.deck_type == DeckType.PLASMA:
            average = (ctx.chips + ctx.mult) / 2
            ctx.chips = average
            ctx.mult = average


# ===================================================================
# Default pipeline
# ===================================================================

DEFAULT_STAGES: list[ScoringStage] = [
    BossBlindStage(),
    OnPlayedJokerStage(),
    CardScoringStage(),
    HeldInHandStage(),
    IndependentJokerStage(),
    ConsumableScoringStage(),
    PlasmaDeckStage(),
]


# ===================================================================
# Engine
# ===================================================================


class ScoringEngine:
    """Iterates an ordered list of ``ScoringStage`` objects.

    Parameters
    ----------
    state:
        Current ``GameState`` (read during scoring).
    event_bus:
        ``EventBus`` for scoring events.
    stages:
        Optional custom stage list.  Defaults to ``DEFAULT_STAGES``.
    """

    def __init__(
        self,
        state: GameState,
        event_bus: EventBus,
        stages: list[ScoringStage] | None = None,
    ) -> None:
        self.state = state
        self.events = event_bus
        self.stages = stages if stages is not None else DEFAULT_STAGES

    def _count_retriggers(
        self,
        card: Card,
        evaluation: HandEvaluation,
        *,
        is_played: bool,
    ) -> int:
        """Backward-compatible wrapper for external callers.

        Delegates to the module-level ``_count_retriggers`` by
        constructing a minimal ``ScoringContext``.
        """
        ctx = ScoringContext(
            state=self.state,
            evaluation=evaluation,
            events=self.events,
        )
        return _count_retriggers(card, ctx, is_played=is_played)

    def score_hand(
        self, evaluation: HandEvaluation,
    ) -> ScoringResult:
        """Execute the full scoring pipeline and return the result."""
        ctx = ScoringContext(
            state=self.state,
            evaluation=evaluation,
            events=self.events,
        )

        for stage in self.stages:
            stage.apply(ctx)

        total_score = max(0, int(ctx.chips * ctx.mult))

        return ScoringResult(
            hand_type=evaluation.hand_type,
            chips=ctx.chips,
            mult=ctx.mult,
            total_score=total_score,
            scoring_cards=ctx.scoring_cards,
        )


# ===================================================================
# Shared helpers used by multiple stages
# ===================================================================


def _score_single_card(card: Card, ctx: ScoringContext) -> None:
    """Score a single played card through steps 2a-2e."""
    card_chips = card.base_chips
    if card.enhancement == Enhancement.STONE:
        card_chips = 50
    if card.enhancement == Enhancement.BONUS:
        card_chips += 30
    ctx.chips += card_chips

    if card.enhancement == Enhancement.MULT:
        ctx.mult += 4
    if card.enhancement == Enhancement.GLASS:
        ctx.mult *= 2.0
    if card.enhancement == Enhancement.LUCKY:
        if random.random() < 0.2:
            ctx.mult += 20

    if card.edition == Edition.FOIL:
        ctx.chips += 50
    if card.edition == Edition.HOLOGRAPHIC:
        ctx.mult += 10
    if card.edition == Edition.POLYCHROME:
        ctx.mult *= 1.5

    for joker in ctx.state.jokers:
        ctx.chips, ctx.mult = _apply_joker_on_scored(joker, card, ctx)

    ctx.events.emit(
        EventType.CARD_SCORED,
        state=ctx.state,
        card=card,
        chips=ctx.chips,
        mult=ctx.mult,
    )


def _count_retriggers(
    card: Card,
    ctx: ScoringContext,
    *,
    is_played: bool,
) -> int:
    """Count retriggers from Red Seal + Joker handlers."""
    count = 0
    if card.seal == Seal.RED:
        count += 1
    for joker in ctx.state.jokers:
        handler = create_joker_handler(joker, ctx.state, ctx.events)
        count += handler.retrigger_count(
            card, ctx.evaluation, is_played=is_played,
        )
    return count


def _has_splash_joker(state: GameState) -> bool:
    """Check if Splash Joker is active."""
    return any(j.name == "Splash" for j in state.jokers)


def _apply_joker_on_scored(
    joker: JokerCard,
    card: Card,
    ctx: ScoringContext,
) -> tuple[float, float]:
    """Stage 2e: Joker effects per scoring card."""
    handler = create_joker_handler(joker, ctx.state, ctx.events)
    return handler.on_scored(card, ctx.evaluation, ctx.chips, ctx.mult)


def _apply_joker_on_held(
    joker: JokerCard,
    card: Card,
    ctx: ScoringContext,
) -> tuple[float, float]:
    """Stage 3: Joker effects per held card."""
    handler = create_joker_handler(joker, ctx.state, ctx.events)
    return handler.on_held(card, ctx.evaluation, ctx.chips, ctx.mult)


# ===================================================================
# Hypothetical (read-only) scoring for counterfactual training
# ===================================================================


def score_hand_hypothetical(
    cards: list[Card],
    hand_levels: dict[HandType, HandLevel],
) -> int:
    """Score a set of cards without touching game state.

    Evaluates the poker hand type, looks up base chips/mult from
    *hand_levels*, adds per-card chip contributions, and returns
    ``int(chips * mult)``.  Joker effects, enhancements, editions,
    and boss blinds are ignored — this provides a fast, pure
    approximation used for counterfactual Q-network targets.

    Parameters
    ----------
    cards:
        The 1-5 cards to evaluate.
    hand_levels:
        Current ``HandLevel`` mapping (accounts for Planet upgrades).

    Returns
    -------
    Estimated total score (non-negative).
    """
    if not cards:
        return 0
    evaluation = _evaluate_for_hypothetical(cards)
    level = hand_levels.get(evaluation.hand_type)
    if level is None:
        from balatro.engine.constants import HAND_BASE_VALUES
        vals = HAND_BASE_VALUES.get(evaluation.hand_type.name)
        if vals is None:
            return 0
        base_chips, base_mult = float(vals[0]), float(vals[1])
    else:
        base_chips = float(level.current_chips)
        base_mult = float(level.current_mult)

    chips = base_chips
    for card in evaluation.scoring_cards:
        chips += card.base_chips
    return max(0, int(chips * base_mult))


def _evaluate_for_hypothetical(cards: list[Card]) -> HandEvaluation:
    """Thin wrapper around ``evaluate_hand`` for hypothetical use."""
    from balatro.engine.hand_evaluator import evaluate_hand
    return evaluate_hand(cards)
