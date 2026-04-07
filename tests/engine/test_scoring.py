"""Tests for the full scoring pipeline and activation sequence (Phase 3).

11 specific test cases from Section 4.4, each with hand-computed expected
scores, plus additional tests for pipeline mechanics.
"""

from __future__ import annotations

import pytest

from balatro.engine.constants import HAND_BASE_VALUES
from balatro.engine.events import EventBus
from balatro.engine.hand_evaluator import HandEvaluation, evaluate_hand
from balatro.engine.models import (
    Card,
    DeckType,
    Edition,
    Enhancement,
    GameState,
    HandLevel,
    HandType,
    JokerCard,
    JokerRarity,
    Rank,
    Seal,
    Suit,
)
from balatro.engine.scoring import (
    BossBlindStage,
    CardScoringStage,
    ConsumableScoringStage,
    DEFAULT_STAGES,
    HeldInHandStage,
    IndependentJokerStage,
    OnPlayedJokerStage,
    PlasmaDeckStage,
    ScoringContext,
    ScoringEngine,
    ScoringResult,
    ScoringStage,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _c(rank: Rank, suit: Suit, **kwargs: object) -> Card:
    """Shorthand card constructor."""
    return Card(rank=rank, suit=suit, **kwargs)  # type: ignore[arg-type]


S, H, C, D = Suit.SPADES, Suit.HEARTS, Suit.CLUBS, Suit.DIAMONDS


def _init_hand_levels() -> dict[HandType, HandLevel]:
    """Build hand levels from constants at level 1."""
    levels: dict[HandType, HandLevel] = {}
    for ht in HandType:
        bc, bm, cpl, mpl = HAND_BASE_VALUES[ht.name]
        levels[ht] = HandLevel(
            hand_type=ht, base_chips=bc, base_mult=bm,
            chips_per_level=cpl, mult_per_level=mpl,
        )
    return levels


def _make_state(
    *,
    deck_type: DeckType = DeckType.RED,
    jokers: list[JokerCard] | None = None,
    hand: list[Card] | None = None,
) -> GameState:
    """Create a minimal GameState for scoring tests."""
    return GameState(
        deck_type=deck_type,
        hand_levels=_init_hand_levels(),
        jokers=jokers or [],
        hand=hand or [],
    )


def _score(
    state: GameState,
    played_cards: list[Card],
) -> ScoringResult:
    """Evaluate and score played cards."""
    evaluation = evaluate_hand(played_cards)
    engine = ScoringEngine(state, EventBus())
    return engine.score_hand(evaluation)


def _joker(name: str = "Joker", edition: Edition = Edition.NONE) -> JokerCard:
    """Create a minimal JokerCard for testing."""
    return JokerCard(
        joker_id=0, name=name, description="", rarity=JokerRarity.COMMON,
        cost=2, edition=edition,
    )


# ===========================================================================
# TEST 1: Basic High Card, no modifiers
# ===========================================================================
#
# Play: Ace of Spades (base_chips = 11)
# Hand base: HIGH_CARD = (5, 1)
# chips = 5 + 11 = 16, mult = 1
# Score = 16 * 1 = 16


class TestCase1HighCard:
    """Basic High Card with no modifiers."""

    def test_score(self) -> None:
        state = _make_state()
        result = _score(state, [_c(Rank.ACE, S)])
        assert result.hand_type == HandType.HIGH_CARD
        assert result.total_score == 16


# ===========================================================================
# TEST 2: Pair of 10s
# ===========================================================================
#
# Play: 10S, 10H
# Hand base: PAIR = (10, 2)
# Card chips: 10 + 10 = 20
# chips = 10 + 20 = 30, mult = 2
# Score = 30 * 2 = 60


class TestCase2PairOfTens:
    """Pair of 10s."""

    def test_score(self) -> None:
        state = _make_state()
        result = _score(state, [_c(Rank.TEN, S), _c(Rank.TEN, H)])
        assert result.hand_type == HandType.PAIR
        assert result.total_score == 60


# ===========================================================================
# TEST 3: Flush with one Foil card
# ===========================================================================
#
# Play: 2S, 4S, 6S, 8S, KS(Foil) — non-consecutive to avoid straight
# Hand base: FLUSH = (35, 4)
# Card chips: 2+4+6+8+10 = 30 (King = 10 chips)
# Foil on KS: +50 chips when scored
# chips = 35 + 30 + 50 = 115, mult = 4
# Score = 115 * 4 = 460


class TestCase3FlushWithFoil:
    """Flush with one Foil edition card."""

    def test_score(self) -> None:
        state = _make_state()
        cards = [
            _c(Rank.TWO, S), _c(Rank.FOUR, S), _c(Rank.SIX, S),
            _c(Rank.EIGHT, S), _c(Rank.KING, S, edition=Edition.FOIL),
        ]
        result = _score(state, cards)
        assert result.hand_type == HandType.FLUSH
        assert result.total_score == 460


# ===========================================================================
# TEST 4: Polychrome card on rightmost position (higher total)
# ===========================================================================
#
# Play: King(MULT enhancement), King(Polychrome)
# PAIR base: (10, 2)
# Card 0 (King, MULT): +10 chips, +4 mult -> chips=20, mult=6
# Card 1 (King, Poly): +10 chips, x1.5 mult -> chips=30, mult=9
# Score = 30 * 9 = 270


class TestCase4PolyRight:
    """Polychrome card rightmost with MULT card left — higher total."""

    def test_score(self) -> None:
        state = _make_state()
        cards = [
            _c(Rank.KING, S, enhancement=Enhancement.MULT),
            _c(Rank.KING, H, edition=Edition.POLYCHROME),
        ]
        result = _score(state, cards)
        assert result.hand_type == HandType.PAIR
        assert result.total_score == 270


# ===========================================================================
# TEST 5: Polychrome card on leftmost position (lower total)
# ===========================================================================
#
# Play: King(Polychrome), King(MULT enhancement)
# PAIR base: (10, 2)
# Card 0 (King, Poly): +10 chips, x1.5 mult -> chips=20, mult=3
# Card 1 (King, MULT): +10 chips, +4 mult -> chips=30, mult=7
# Score = 30 * 7 = 210


class TestCase5PolyLeft:
    """Polychrome card leftmost with MULT card right — lower total."""

    def test_score(self) -> None:
        state = _make_state()
        cards = [
            _c(Rank.KING, S, edition=Edition.POLYCHROME),
            _c(Rank.KING, H, enhancement=Enhancement.MULT),
        ]
        result = _score(state, cards)
        assert result.hand_type == HandType.PAIR
        assert result.total_score == 210

    def test_poly_ordering_matters(self) -> None:
        """Test 4 gives a higher score than test 5."""
        state = _make_state()
        right = _score(state, [
            _c(Rank.KING, S, enhancement=Enhancement.MULT),
            _c(Rank.KING, H, edition=Edition.POLYCHROME),
        ])
        left = _score(state, [
            _c(Rank.KING, S, edition=Edition.POLYCHROME),
            _c(Rank.KING, H, enhancement=Enhancement.MULT),
        ])
        assert right.total_score > left.total_score


# ===========================================================================
# TEST 6: Held Steel card
# ===========================================================================
#
# Play: Ace of Spades (HIGH_CARD)
# Held: one Steel card in hand
# HIGH_CARD base: (5, 1)
# Ace: +11 chips -> chips=16, mult=1
# Stage 3: Steel held -> mult *= 1.5 -> mult=1.5
# Score = 16 * 1.5 = 24


class TestCase6HeldSteel:
    """Held Steel card multiplies mult by 1.5."""

    def test_score(self) -> None:
        played = [_c(Rank.ACE, S)]
        held_steel = _c(Rank.TWO, H, enhancement=Enhancement.STEEL)
        state = _make_state(hand=played + [held_steel])
        evaluation = evaluate_hand(played)
        engine = ScoringEngine(state, EventBus())
        result = engine.score_hand(evaluation)
        assert result.total_score == 24


# ===========================================================================
# TEST 7: Red Seal card (retrigger once)
# ===========================================================================
#
# Play: Ace of Spades with Red Seal
# HIGH_CARD base: (5, 1)
# Card (Ace, Red): +11 chips -> chips=16, mult=1
# Retrigger: +11 chips again -> chips=27, mult=1
# Score = 27 * 1 = 27


class TestCase7RedSeal:
    """Red Seal causes one retrigger — card scores twice."""

    def test_score(self) -> None:
        state = _make_state()
        cards = [_c(Rank.ACE, S, seal=Seal.RED)]
        result = _score(state, cards)
        assert result.hand_type == HandType.HIGH_CARD
        assert result.total_score == 27


# ===========================================================================
# TEST 8: Glass card
# ===========================================================================
#
# Play: Ace of Spades with Glass enhancement
# HIGH_CARD base: (5, 1)
# Ace (Glass): +11 chips -> chips=16; Glass x2 mult -> mult=2
# Score = 16 * 2 = 32


class TestCase8Glass:
    """Glass enhancement gives x2 mult."""

    def test_score(self) -> None:
        state = _make_state()
        cards = [_c(Rank.ACE, S, enhancement=Enhancement.GLASS)]
        result = _score(state, cards)
        assert result.hand_type == HandType.HIGH_CARD
        assert result.total_score == 32


# ===========================================================================
# TEST 9: Mult Joker (+4) LEFT of Polychrome Joker (x1.5) — correct ordering
# ===========================================================================
#
# Play: Ace of Spades
# Jokers: [Joker(+4 mult), SomeJoker(Poly edition)]
# HIGH_CARD base: (5, 1)
# Ace: +11 chips -> chips=16, mult=1
# Stage 4:
#   Joker 0: independent +4 mult -> mult=5
#   Joker 1: Poly edition -> mult *= 1.5 -> mult=7.5
# Score = 16 * 7.5 = 120


class TestCase9JokerOrdering:
    """Mult Joker left of Polychrome Joker — higher total."""

    def test_score(self) -> None:
        state = _make_state(jokers=[
            _joker("Joker"),
            _joker("Placeholder", edition=Edition.POLYCHROME),
        ])
        result = _score(state, [_c(Rank.ACE, S)])
        assert result.total_score == 120


# ===========================================================================
# TEST 10: Reverse Joker ordering — lower score
# ===========================================================================
#
# Play: Ace of Spades
# Jokers: [SomeJoker(Poly edition), Joker(+4 mult)]
# HIGH_CARD base: (5, 1)
# Ace: +11 chips -> chips=16, mult=1
# Stage 4:
#   Joker 0: Poly edition -> mult *= 1.5 -> mult=1.5
#   Joker 1: independent +4 mult -> mult=5.5
# Score = 16 * 5.5 = 88


class TestCase10ReverseJokerOrdering:
    """Polychrome Joker left of Mult Joker — lower total."""

    def test_score(self) -> None:
        state = _make_state(jokers=[
            _joker("Placeholder", edition=Edition.POLYCHROME),
            _joker("Joker"),
        ])
        result = _score(state, [_c(Rank.ACE, S)])
        assert result.total_score == 88

    def test_joker_ordering_matters(self) -> None:
        """Test 9 gives higher score than test 10."""
        high = _score(
            _make_state(jokers=[
                _joker("Joker"),
                _joker("Placeholder", edition=Edition.POLYCHROME),
            ]),
            [_c(Rank.ACE, S)],
        )
        low = _score(
            _make_state(jokers=[
                _joker("Placeholder", edition=Edition.POLYCHROME),
                _joker("Joker"),
            ]),
            [_c(Rank.ACE, S)],
        )
        assert high.total_score > low.total_score


# ===========================================================================
# TEST 11: Plasma Deck scoring
# ===========================================================================
#
# Play: Pair of Aces (11+11)
# PAIR base: (10, 2)
# chips = 10 + 11 + 11 = 32, mult = 2
# Plasma: average = (32+2)/2 = 17
# chips=17, mult=17
# Score = 17 * 17 = 289


class TestCase11PlasmaDeck:
    """Plasma Deck averages chips and mult."""

    def test_score(self) -> None:
        state = _make_state(deck_type=DeckType.PLASMA)
        cards = [_c(Rank.ACE, S), _c(Rank.ACE, H)]
        result = _score(state, cards)
        assert result.hand_type == HandType.PAIR
        assert result.total_score == 289


# ===========================================================================
# Additional scoring pipeline tests
# ===========================================================================


class TestBonusEnhancement:
    """Bonus enhancement adds +30 chips."""

    def test_bonus_card(self) -> None:
        # HIGH_CARD base: (5, 1), Ace base=11, Bonus=+30
        # chips = 5 + 11 + 30 = 46, mult = 1
        # Score = 46
        state = _make_state()
        cards = [_c(Rank.ACE, S, enhancement=Enhancement.BONUS)]
        result = _score(state, cards)
        assert result.total_score == 46


class TestStoneEnhancement:
    """Stone enhancement overrides base chips to 50."""

    def test_stone_card_in_pair(self) -> None:
        # Play Pair of 2s where one is Stone
        # Stone card doesn't contribute to pair detection — but if it's there...
        # Actually Stone cards are excluded from rankable cards,
        # so this would be HIGH_CARD with one rankable 2
        # HIGH_CARD base: (5, 1), 2 base=2
        # Stone card: if Splash active → scores with 50 chips
        # Without Splash, Stone card is non-scoring
        state = _make_state()
        cards = [
            _c(Rank.TWO, S),
            _c(Rank.THREE, H, enhancement=Enhancement.STONE),
        ]
        result = _score(state, cards)
        assert result.hand_type == HandType.HIGH_CARD
        # Only the 2 scores: chips = 5 + 2 = 7, mult = 1, score = 7
        assert result.total_score == 7


class TestHolographicEdition:
    """Holographic edition adds +10 mult."""

    def test_holo_card(self) -> None:
        # HIGH_CARD base: (5, 1), Ace base=11, Holo=+10 mult
        # chips = 5 + 11 = 16, mult = 1 + 10 = 11
        # Score = 16 * 11 = 176
        state = _make_state()
        cards = [_c(Rank.ACE, S, edition=Edition.HOLOGRAPHIC)]
        result = _score(state, cards)
        assert result.total_score == 176


class TestMultipleEnhancements:
    """Multiple cards with different enhancements in a hand."""

    def test_pair_with_mixed_enhancements(self) -> None:
        # PAIR of Aces: one Glass (x2 mult), one Bonus (+30 chips)
        # PAIR base: (10, 2)
        # Card 0 (Ace, Glass): +11 chips -> 21; x2 mult -> 4
        # Card 1 (Ace, Bonus): +11+30=41 chips -> 62; mult stays 4
        # Score = 62 * 4 = 248
        state = _make_state()
        cards = [
            _c(Rank.ACE, S, enhancement=Enhancement.GLASS),
            _c(Rank.ACE, H, enhancement=Enhancement.BONUS),
        ]
        result = _score(state, cards)
        assert result.total_score == 248


class TestFoilJokerEdition:
    """Joker with Foil edition adds +50 chips in Stage 4."""

    def test_foil_joker(self) -> None:
        # HIGH_CARD Ace: chips=16, mult=1
        # Stage 4: Joker(Foil): +50 chips, then independent +4 mult
        # chips=66, mult=5
        # Score = 66 * 5 = 330
        state = _make_state(jokers=[_joker("Joker", edition=Edition.FOIL)])
        result = _score(state, [_c(Rank.ACE, S)])
        assert result.total_score == 330


class TestScoringResult:
    """ScoringResult provides correct breakdown."""

    def test_result_fields(self) -> None:
        state = _make_state()
        result = _score(state, [_c(Rank.ACE, S)])
        assert result.chips == 16.0
        assert result.mult == 1.0
        assert result.hand_type == HandType.HIGH_CARD
        assert result.total_score == 16


# ===========================================================================
# Chain of Responsibility architecture tests (Remediation Item 5)
# ===========================================================================


def _ctx(
    state: GameState | None = None,
    played: list[Card] | None = None,
) -> ScoringContext:
    """Build a ScoringContext for isolated stage testing."""
    s = state or _make_state()
    cards = played or [_c(Rank.ACE, S)]
    ev = evaluate_hand(cards)
    return ScoringContext(
        state=s,
        evaluation=ev,
        events=EventBus(),
    )


class TestScoringStageProtocol:
    """Verify all stage classes conform to the ScoringStage protocol."""

    @pytest.mark.parametrize("stage_cls", [
        BossBlindStage,
        OnPlayedJokerStage,
        CardScoringStage,
        HeldInHandStage,
        IndependentJokerStage,
        ConsumableScoringStage,
        PlasmaDeckStage,
    ])
    def test_conforms_to_protocol(
        self, stage_cls: type,
    ) -> None:
        instance = stage_cls()
        assert isinstance(instance, ScoringStage)

    def test_default_stages_length(self) -> None:
        assert len(DEFAULT_STAGES) == 7


class TestBossBlindStage:
    """Stage 0 applies base hand chips/mult."""

    def test_adds_base_values(self) -> None:
        ctx = _ctx()
        BossBlindStage().apply(ctx)
        assert ctx.chips == 5.0
        assert ctx.mult == 1.0


class TestOnPlayedJokerStage:
    """Stage 1 iterates jokers (stubs return unchanged)."""

    def test_no_jokers_noop(self) -> None:
        ctx = _ctx()
        ctx.chips, ctx.mult = 10.0, 2.0
        OnPlayedJokerStage().apply(ctx)
        assert ctx.chips == 10.0
        assert ctx.mult == 2.0


class TestCardScoringStage:
    """Stage 2 scores each played card."""

    def test_single_ace(self) -> None:
        ctx = _ctx()
        CardScoringStage().apply(ctx)
        assert ctx.chips == 11.0
        assert ctx.mult == 0.0

    def test_bonus_enhancement(self) -> None:
        cards = [_c(Rank.ACE, S, enhancement=Enhancement.BONUS)]
        ctx = _ctx(played=cards)
        CardScoringStage().apply(ctx)
        assert ctx.chips == 41.0  # 11 + 30

    def test_glass_mult(self) -> None:
        cards = [_c(Rank.ACE, S, enhancement=Enhancement.GLASS)]
        ctx = _ctx(played=cards)
        ctx.mult = 2.0
        CardScoringStage().apply(ctx)
        assert ctx.mult == 4.0  # 2.0 * 2.0

    def test_foil_card_chips(self) -> None:
        cards = [_c(Rank.ACE, S, edition=Edition.FOIL)]
        ctx = _ctx(played=cards)
        CardScoringStage().apply(ctx)
        assert ctx.chips == 61.0  # 11 + 50

    def test_red_seal_retrigger(self) -> None:
        cards = [_c(Rank.ACE, S, seal=Seal.RED)]
        ctx = _ctx(played=cards)
        CardScoringStage().apply(ctx)
        assert ctx.chips == 22.0  # 11 + 11


class TestHeldInHandStage:
    """Stage 3 scores held cards."""

    def test_steel_held_card(self) -> None:
        played = [_c(Rank.ACE, S)]
        held = _c(Rank.TWO, H, enhancement=Enhancement.STEEL)
        state = _make_state(hand=played + [held])
        ctx = _ctx(state=state, played=played)
        ctx.mult = 2.0
        HeldInHandStage().apply(ctx)
        assert ctx.mult == 3.0  # 2.0 * 1.5

    def test_no_held_cards_noop(self) -> None:
        played = [_c(Rank.ACE, S)]
        state = _make_state(hand=played)
        ctx = _ctx(state=state, played=played)
        ctx.mult = 5.0
        HeldInHandStage().apply(ctx)
        assert ctx.mult == 5.0

    def test_played_card_not_double_scored(self) -> None:
        played = [_c(Rank.ACE, S, enhancement=Enhancement.STEEL)]
        state = _make_state(hand=played)
        ctx = _ctx(state=state, played=played)
        ctx.mult = 2.0
        HeldInHandStage().apply(ctx)
        assert ctx.mult == 2.0


class TestIndependentJokerStage:
    """Stage 4 applies edition bonuses and independent effects."""

    def test_base_joker_plus_4_mult(self) -> None:
        state = _make_state(jokers=[_joker("Joker")])
        ctx = _ctx(state=state)
        IndependentJokerStage().apply(ctx)
        assert ctx.mult == 4.0

    def test_foil_joker_chips(self) -> None:
        state = _make_state(
            jokers=[_joker("Placeholder", edition=Edition.FOIL)],
        )
        ctx = _ctx(state=state)
        IndependentJokerStage().apply(ctx)
        assert ctx.chips == 50.0

    def test_holo_joker_mult(self) -> None:
        state = _make_state(
            jokers=[_joker("Placeholder", edition=Edition.HOLOGRAPHIC)],
        )
        ctx = _ctx(state=state)
        IndependentJokerStage().apply(ctx)
        assert ctx.mult == 10.0

    def test_poly_joker_mult(self) -> None:
        state = _make_state(
            jokers=[_joker("Placeholder", edition=Edition.POLYCHROME)],
        )
        ctx = _ctx(state=state)
        ctx.mult = 4.0
        IndependentJokerStage().apply(ctx)
        assert ctx.mult == 6.0  # 4.0 * 1.5


class TestPlasmaDeckStage:
    """Stage 6 averages chips and mult for Plasma Deck."""

    def test_plasma_averages(self) -> None:
        state = _make_state(deck_type=DeckType.PLASMA)
        ctx = _ctx(state=state)
        ctx.chips, ctx.mult = 32.0, 2.0
        PlasmaDeckStage().apply(ctx)
        assert ctx.chips == 17.0
        assert ctx.mult == 17.0

    def test_non_plasma_noop(self) -> None:
        state = _make_state(deck_type=DeckType.RED)
        ctx = _ctx(state=state)
        ctx.chips, ctx.mult = 32.0, 2.0
        PlasmaDeckStage().apply(ctx)
        assert ctx.chips == 32.0
        assert ctx.mult == 2.0


class TestCustomPipeline:
    """Verify the engine supports custom stage injection."""

    def test_empty_pipeline(self) -> None:
        state = _make_state()
        engine = ScoringEngine(state, EventBus(), stages=[])
        result = engine.score_hand(evaluate_hand([_c(Rank.ACE, S)]))
        assert result.total_score == 0

    def test_single_stage(self) -> None:
        state = _make_state()
        engine = ScoringEngine(
            state, EventBus(), stages=[BossBlindStage()],
        )
        result = engine.score_hand(evaluate_hand([_c(Rank.ACE, S)]))
        assert result.chips == 5.0
        assert result.mult == 1.0
        assert result.total_score == 5

    def test_stages_execute_in_order(self) -> None:
        """Reversed stage list produces different result.

        Plasma Deck averaging is order-dependent: running it before
        card scoring yields a fundamentally different result.
        """
        state = _make_state(deck_type=DeckType.PLASMA)
        cards = [_c(Rank.ACE, S), _c(Rank.ACE, H)]
        ev = evaluate_hand(cards)

        normal = ScoringEngine(state, EventBus())
        r_normal = normal.score_hand(ev)
        assert r_normal.total_score == 289

        reversed_stages = list(reversed(DEFAULT_STAGES))
        reversed_engine = ScoringEngine(
            state, EventBus(), stages=reversed_stages,
        )
        r_reversed = reversed_engine.score_hand(ev)

        assert r_normal.total_score != r_reversed.total_score
