"""Tests for the Joker handler system: base class, registry, and all handlers."""

from __future__ import annotations

import pytest

from balatro.engine.events import EventBus
from balatro.engine.hand_evaluator import HandEvaluation, evaluate_hand, hand_contains
from balatro.engine.joker_registry import (
    JOKER_HANDLERS,
    create_joker_handler,
    register_joker,
)
from balatro.engine.jokers import (
    HandTypeChipJoker,
    HandTypeMultJoker,
    HandTypeXMultJoker,
    JokerHandler,
    SuitChipJoker,
    SuitMultJoker,
)
from balatro.engine.models import (
    Card,
    DeckType,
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
from balatro.engine.constants import HAND_BASE_VALUES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _c(rank: Rank, suit: Suit, **kwargs: object) -> Card:
    """Shorthand card constructor."""
    return Card(rank=rank, suit=suit, **kwargs)  # type: ignore[arg-type]


S, H, C, D = Suit.SPADES, Suit.HEARTS, Suit.CLUBS, Suit.DIAMONDS


def _joker_card(name: str = "TestJoker", **kwargs: object) -> JokerCard:
    """Create a minimal JokerCard."""
    return JokerCard(
        joker_id=0, name=name, description="", rarity=JokerRarity.COMMON,
        cost=2, **kwargs,  # type: ignore[arg-type]
    )


def _state(**kwargs: object) -> GameState:
    """Create a minimal GameState."""
    levels: dict[HandType, HandLevel] = {}
    for ht in HandType:
        bc, bm, cpl, mpl = HAND_BASE_VALUES[ht.name]
        levels[ht] = HandLevel(
            hand_type=ht, base_chips=bc, base_mult=bm,
            chips_per_level=cpl, mult_per_level=mpl,
        )
    return GameState(deck_type=DeckType.RED, hand_levels=levels, **kwargs)  # type: ignore[arg-type]


def _eval_pair() -> HandEvaluation:
    """Simple Pair evaluation."""
    return evaluate_hand([_c(Rank.KING, S), _c(Rank.KING, H)])


def _eval_high() -> HandEvaluation:
    """Simple High Card evaluation."""
    return evaluate_hand([_c(Rank.ACE, S)])


def _eval_straight() -> HandEvaluation:
    """Simple Straight evaluation."""
    return evaluate_hand([
        _c(Rank.FIVE, S), _c(Rank.SIX, H), _c(Rank.SEVEN, C),
        _c(Rank.EIGHT, D), _c(Rank.NINE, S),
    ])


def _eval_flush() -> HandEvaluation:
    """Simple Flush evaluation."""
    return evaluate_hand([
        _c(Rank.TWO, S), _c(Rank.FOUR, S), _c(Rank.SIX, S),
        _c(Rank.EIGHT, S), _c(Rank.KING, S),
    ])


def _eval_three() -> HandEvaluation:
    """Simple Three of a Kind evaluation."""
    return evaluate_hand([_c(Rank.SEVEN, S), _c(Rank.SEVEN, H), _c(Rank.SEVEN, C)])


def _eval_two_pair() -> HandEvaluation:
    """Simple Two Pair evaluation."""
    return evaluate_hand([
        _c(Rank.FIVE, S), _c(Rank.FIVE, H),
        _c(Rank.KING, C), _c(Rank.KING, D),
        _c(Rank.TWO, S),
    ])


def _handler(name: str, state: GameState | None = None) -> JokerHandler:
    """Create a registered handler by name."""
    st = state or _state()
    jc = _joker_card(name)
    return create_joker_handler(jc, st, EventBus())


# ===========================================================================
# JokerHandler base class
# ===========================================================================


class TestJokerHandlerBase:
    """Base JokerHandler returns no-op defaults for all hooks."""

    def setup_method(self) -> None:
        self.handler = JokerHandler(_joker_card(), _state(), EventBus())
        self.eval = _eval_pair()

    def test_on_played_returns_unchanged(self) -> None:
        assert self.handler.on_played(self.eval, 10.0, 5.0) == (10.0, 5.0)

    def test_on_scored_returns_unchanged(self) -> None:
        card = _c(Rank.ACE, S)
        assert self.handler.on_scored(card, self.eval, 10.0, 5.0) == (10.0, 5.0)

    def test_on_held_returns_unchanged(self) -> None:
        card = _c(Rank.ACE, S)
        assert self.handler.on_held(card, self.eval, 10.0, 5.0) == (10.0, 5.0)

    def test_independent_returns_unchanged(self) -> None:
        assert self.handler.independent(self.eval, 10.0, 5.0) == (10.0, 5.0)

    def test_on_discard_returns_none(self) -> None:
        assert self.handler.on_discard([_c(Rank.ACE, S)]) is None

    def test_on_round_end_returns_none(self) -> None:
        assert self.handler.on_round_end() is None

    def test_on_blind_select_returns_none(self) -> None:
        assert self.handler.on_blind_select() is None

    def test_on_shop_enter_returns_none(self) -> None:
        assert self.handler.on_shop_enter() is None

    def test_stores_joker_card(self) -> None:
        jc = _joker_card("SomeJoker")
        handler = JokerHandler(jc, _state(), EventBus())
        assert handler.joker is jc

    def test_stores_state(self) -> None:
        state = _state()
        handler = JokerHandler(_joker_card(), state, EventBus())
        assert handler.state is state

    def test_stores_event_bus(self) -> None:
        bus = EventBus()
        handler = JokerHandler(_joker_card(), _state(), bus)
        assert handler.events is bus


# ===========================================================================
# Joker Registry
# ===========================================================================


class TestJokerRegistry:
    """Registration decorator and factory function."""

    def test_register_joker_adds_to_registry(self) -> None:
        @register_joker("_TestDummyJoker")
        class _DummyHandler(JokerHandler):
            pass

        assert "_TestDummyJoker" in JOKER_HANDLERS
        assert JOKER_HANDLERS["_TestDummyJoker"] is _DummyHandler
        del JOKER_HANDLERS["_TestDummyJoker"]

    def test_register_preserves_class(self) -> None:
        @register_joker("_TestPreserve")
        class _PreserveHandler(JokerHandler):
            pass

        assert _PreserveHandler.__name__ == "_PreserveHandler"
        del JOKER_HANDLERS["_TestPreserve"]

    def test_create_handler_returns_registered(self) -> None:
        @register_joker("_TestCreate")
        class _CreateHandler(JokerHandler):
            pass

        jc = _joker_card("_TestCreate")
        handler = create_joker_handler(jc, _state(), EventBus())
        assert isinstance(handler, _CreateHandler)
        del JOKER_HANDLERS["_TestCreate"]

    def test_create_handler_falls_back_to_base(self) -> None:
        jc = _joker_card("_NonExistentJoker")
        handler = create_joker_handler(jc, _state(), EventBus())
        assert type(handler) is JokerHandler

    def test_factory_passes_args(self) -> None:
        @register_joker("_TestArgs")
        class _ArgsHandler(JokerHandler):
            pass

        jc = _joker_card("_TestArgs")
        state = _state()
        bus = EventBus()
        handler = create_joker_handler(jc, state, bus)
        assert handler.joker is jc
        assert handler.state is state
        assert handler.events is bus
        del JOKER_HANDLERS["_TestArgs"]


# ===========================================================================
# Hand containment
# ===========================================================================


class TestHandContains:
    """Verify hand_contains lookup table."""

    def test_pair_contains_pair(self) -> None:
        assert hand_contains(HandType.PAIR, HandType.PAIR)

    def test_three_of_a_kind_contains_pair(self) -> None:
        assert hand_contains(HandType.THREE_OF_A_KIND, HandType.PAIR)

    def test_full_house_contains_two_pair(self) -> None:
        assert hand_contains(HandType.FULL_HOUSE, HandType.TWO_PAIR)

    def test_four_of_a_kind_does_not_contain_two_pair(self) -> None:
        assert not hand_contains(HandType.FOUR_OF_A_KIND, HandType.TWO_PAIR)

    def test_straight_flush_contains_straight(self) -> None:
        assert hand_contains(HandType.STRAIGHT_FLUSH, HandType.STRAIGHT)

    def test_straight_flush_contains_flush(self) -> None:
        assert hand_contains(HandType.STRAIGHT_FLUSH, HandType.FLUSH)

    def test_high_card_contains_nothing(self) -> None:
        assert not hand_contains(HandType.HIGH_CARD, HandType.PAIR)


# ===========================================================================
# CATEGORY 1: Flat Chip/Mult Jokers (at least 5 tested)
# ===========================================================================


class TestFlatJokers:
    """Verify flat Jokers add the correct chip/mult amounts."""

    def test_base_joker_adds_4_mult(self) -> None:
        h = _handler("Joker")
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 4.0

    def test_jolly_joker_pair(self) -> None:
        h = _handler("Jolly Joker")
        c, m = h.independent(_eval_pair(), 0.0, 0.0)
        assert m == 8.0

    def test_jolly_joker_no_pair(self) -> None:
        h = _handler("Jolly Joker")
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 0.0

    def test_sly_joker_pair(self) -> None:
        h = _handler("Sly Joker")
        c, m = h.independent(_eval_pair(), 0.0, 0.0)
        assert c == 50.0

    def test_sly_joker_no_pair(self) -> None:
        h = _handler("Sly Joker")
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 0.0

    def test_half_joker_3_or_fewer(self) -> None:
        h = _handler("Half Joker")
        ev = evaluate_hand([_c(Rank.ACE, S)])
        c, m = h.independent(ev, 0.0, 0.0)
        assert m == 20.0

    def test_half_joker_more_than_3(self) -> None:
        h = _handler("Half Joker")
        ev = evaluate_hand([
            _c(Rank.TWO, S), _c(Rank.FOUR, S), _c(Rank.SIX, S),
            _c(Rank.EIGHT, S), _c(Rank.KING, S),
        ])
        c, m = h.independent(ev, 0.0, 0.0)
        assert m == 0.0

    def test_banner_with_discards(self) -> None:
        state = _state(discards_remaining=3)
        h = _handler("Banner", state)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 90.0

    def test_banner_zero_discards(self) -> None:
        state = _state(discards_remaining=0)
        h = _handler("Banner", state)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 0.0

    def test_abstract_joker_counts_jokers(self) -> None:
        jc1 = _joker_card("Abstract Joker")
        jc2 = _joker_card("SomeOther")
        state = _state(jokers=[jc1, jc2])
        handler = create_joker_handler(jc1, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 0.0)
        assert m == 6.0  # 3 * 2 jokers

    def test_zany_joker_three_of_a_kind(self) -> None:
        h = _handler("Zany Joker")
        c, m = h.independent(_eval_three(), 0.0, 0.0)
        assert m == 12.0

    def test_mad_joker_two_pair(self) -> None:
        h = _handler("Mad Joker")
        c, m = h.independent(_eval_two_pair(), 0.0, 0.0)
        assert m == 10.0

    def test_crazy_joker_straight(self) -> None:
        h = _handler("Crazy Joker")
        c, m = h.independent(_eval_straight(), 0.0, 0.0)
        assert m == 12.0

    def test_droll_joker_flush(self) -> None:
        h = _handler("Droll Joker")
        c, m = h.independent(_eval_flush(), 0.0, 0.0)
        assert m == 10.0

    def test_wily_joker_three(self) -> None:
        h = _handler("Wily Joker")
        c, m = h.independent(_eval_three(), 0.0, 0.0)
        assert c == 100.0

    def test_clever_joker_two_pair(self) -> None:
        h = _handler("Clever Joker")
        c, m = h.independent(_eval_two_pair(), 0.0, 0.0)
        assert c == 80.0

    def test_devious_joker_straight(self) -> None:
        h = _handler("Devious Joker")
        c, m = h.independent(_eval_straight(), 0.0, 0.0)
        assert c == 100.0

    def test_crafty_joker_flush(self) -> None:
        h = _handler("Crafty Joker")
        c, m = h.independent(_eval_flush(), 0.0, 0.0)
        assert c == 80.0

    def test_gros_michel_adds_15_mult(self) -> None:
        h = _handler("Gros Michel")
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 15.0

    def test_blue_joker_counts_deck(self) -> None:
        deck = [_c(Rank.ACE, S) for _ in range(40)]
        state = _state(draw_pile=deck)
        h = _handler("Blue Joker", state)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 80.0  # 2 * 40

    def test_mystic_summit_zero_discards(self) -> None:
        state = _state(discards_remaining=0)
        h = _handler("Mystic Summit", state)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 15.0

    def test_mystic_summit_has_discards(self) -> None:
        state = _state(discards_remaining=2)
        h = _handler("Mystic Summit", state)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 0.0

    def test_stuntman_adds_250_chips(self) -> None:
        h = _handler("Stuntman")
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 250.0

    def test_jolly_triggers_on_full_house(self) -> None:
        """Full House contains Pair — Jolly should trigger."""
        ev = evaluate_hand([
            _c(Rank.KING, S), _c(Rank.KING, H), _c(Rank.KING, C),
            _c(Rank.FIVE, D), _c(Rank.FIVE, S),
        ])
        h = _handler("Jolly Joker")
        c, m = h.independent(ev, 0.0, 0.0)
        assert m == 8.0


# ===========================================================================
# CATEGORY 2: Scaling Jokers (at least 3 tested over multiple rounds)
# ===========================================================================


class TestScalingJokers:
    """Verify scaling Jokers accumulate value correctly."""

    # --- Ice Cream: +100, -5 per hand ---

    def test_ice_cream_initial_value(self) -> None:
        h = _handler("Ice Cream")
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 100.0

    def test_ice_cream_decreases_over_hands(self) -> None:
        h = _handler("Ice Cream")
        for _ in range(5):
            h.on_played(_eval_high(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 75.0  # 100 - 5*5

    def test_ice_cream_floors_at_zero(self) -> None:
        h = _handler("Ice Cream")
        for _ in range(25):
            h.on_played(_eval_high(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 0.0

    # --- Green Joker: +1 per hand, -1 per discard ---

    def test_green_joker_gains_on_play(self) -> None:
        h = _handler("Green Joker")
        h.on_played(_eval_high(), 0.0, 0.0)
        h.on_played(_eval_high(), 0.0, 0.0)
        h.on_played(_eval_high(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 3.0

    def test_green_joker_loses_on_discard(self) -> None:
        h = _handler("Green Joker")
        h.on_played(_eval_high(), 0.0, 0.0)
        h.on_played(_eval_high(), 0.0, 0.0)
        h.on_discard([_c(Rank.ACE, S)])
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 1.0  # 2 - 1

    def test_green_joker_floors_at_zero(self) -> None:
        h = _handler("Green Joker")
        h.on_discard([_c(Rank.ACE, S)])
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 0.0

    # --- Runner: +15 Chips per Straight ---

    def test_runner_gains_on_straight(self) -> None:
        h = _handler("Runner")
        h.on_played(_eval_straight(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 15.0

    def test_runner_cumulative(self) -> None:
        h = _handler("Runner")
        h.on_played(_eval_straight(), 0.0, 0.0)
        h.on_played(_eval_straight(), 0.0, 0.0)
        h.on_played(_eval_straight(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 45.0  # 15 * 3

    def test_runner_no_gain_without_straight(self) -> None:
        h = _handler("Runner")
        h.on_played(_eval_pair(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 0.0

    # --- Wee Joker: +8 Chips per scored 2 ---

    def test_wee_joker_gains_on_scored_two(self) -> None:
        h = _handler("Wee Joker")
        card = _c(Rank.TWO, S)
        h.on_scored(card, _eval_high(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 8.0

    def test_wee_joker_no_gain_on_other(self) -> None:
        h = _handler("Wee Joker")
        card = _c(Rank.ACE, S)
        h.on_scored(card, _eval_high(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 0.0

    # --- Red Card: +3 Mult per blind skip ---

    def test_red_card_gains_on_skip(self) -> None:
        h = _handler("Red Card")
        h.on_blind_select()
        h.on_blind_select()
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 6.0

    # --- Ride the Bus: +1 Mult per consecutive no face card ---

    def test_ride_the_bus_gains_without_face(self) -> None:
        h = _handler("Ride the Bus")
        ev = evaluate_hand([_c(Rank.TWO, S)])
        h.on_played(ev, 0.0, 0.0)
        h.on_played(ev, 0.0, 0.0)
        c, m = h.independent(ev, 0.0, 0.0)
        assert m == 2.0

    def test_ride_the_bus_resets_on_face(self) -> None:
        h = _handler("Ride the Bus")
        ev_no = evaluate_hand([_c(Rank.TWO, S)])
        ev_face = evaluate_hand([_c(Rank.KING, S)])
        h.on_played(ev_no, 0.0, 0.0)
        h.on_played(ev_no, 0.0, 0.0)
        h.on_played(ev_face, 0.0, 0.0)
        c, m = h.independent(ev_face, 0.0, 0.0)
        assert m == 0.0

    # --- Obelisk: x1, +0.2 per consecutive non-most-played ---

    def test_obelisk_gains_on_different_hand(self) -> None:
        state = _state(hand_play_counts={"PAIR": 5, "HIGH_CARD": 1})
        h = _handler("Obelisk", state)
        ev = evaluate_hand([_c(Rank.ACE, S)])  # HIGH_CARD
        h.on_played(ev, 0.0, 0.0)
        c, m = h.independent(ev, 0.0, 1.0)
        assert m == pytest.approx(1.2)

    def test_obelisk_resets_on_most_played(self) -> None:
        state = _state(hand_play_counts={"PAIR": 5, "HIGH_CARD": 1})
        h = _handler("Obelisk", state)
        ev = _eval_pair()
        h.on_played(ev, 0.0, 0.0)
        c, m = h.independent(ev, 0.0, 1.0)
        assert m == pytest.approx(1.0)

    # --- Loyalty Card: x4 every 6 hands ---

    def test_loyalty_card_no_trigger_before_6(self) -> None:
        h = _handler("Loyalty Card")
        for _ in range(3):
            h.on_played(_eval_high(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 2.0)
        assert m == 2.0  # no trigger

    def test_loyalty_card_triggers_on_6th(self) -> None:
        h = _handler("Loyalty Card")
        for _ in range(6):
            h.on_played(_eval_high(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 2.0)
        assert m == 8.0  # 2 * 4

    def test_loyalty_card_resets_after_trigger(self) -> None:
        h = _handler("Loyalty Card")
        for _ in range(6):
            h.on_played(_eval_high(), 0.0, 0.0)
        # Trigger the x4 (and reset)
        h.independent(_eval_high(), 0.0, 2.0)
        # Play 3 more - should not trigger
        for _ in range(3):
            h.on_played(_eval_high(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 2.0)
        assert m == 2.0

    # --- Square Joker: +4 Chips if exactly 4 cards ---

    def test_square_joker_gains_on_4_cards(self) -> None:
        h = _handler("Square Joker")
        ev = evaluate_hand([
            _c(Rank.TWO, S), _c(Rank.THREE, H),
            _c(Rank.FOUR, C), _c(Rank.FIVE, D),
        ])
        h.on_played(ev, 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 4.0

    def test_square_joker_no_gain_on_5_cards(self) -> None:
        h = _handler("Square Joker")
        h.on_played(_eval_flush(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 0.0

    # --- Popcorn: +20 Mult, -4 per round ---

    def test_popcorn_initial(self) -> None:
        h = _handler("Popcorn")
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 20.0

    def test_popcorn_decreases_per_round(self) -> None:
        h = _handler("Popcorn")
        h.on_round_end()
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 16.0

    def test_popcorn_multiple_rounds(self) -> None:
        h = _handler("Popcorn")
        for _ in range(3):
            h.on_round_end()
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 8.0  # 20 - 4*3

    # --- Spare Trousers: +2 Mult per Two Pair ---

    def test_spare_trousers_gains(self) -> None:
        h = _handler("Spare Trousers")
        h.on_played(_eval_two_pair(), 0.0, 0.0)
        h.on_played(_eval_two_pair(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 4.0

    # --- Constellation: x1.0, +0.1 per Planet ---

    def test_constellation_initial(self) -> None:
        h = _handler("Constellation")
        c, m = h.independent(_eval_high(), 0.0, 2.0)
        assert m == pytest.approx(2.0)

    def test_constellation_after_planet_use(self) -> None:
        jc = _joker_card("Constellation")
        jc.internal_value = 1.3  # after 3 Planet uses
        state = _state()
        handler = create_joker_handler(jc, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 2.0)
        assert m == pytest.approx(2.6)

    # --- Flash Card: +2 Mult per reroll ---

    def test_flash_card_uses_internal_value(self) -> None:
        jc = _joker_card("Flash Card")
        jc.internal_value = 6  # 3 rerolls * 2
        state = _state()
        handler = create_joker_handler(jc, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 0.0)
        assert m == 6.0

    # --- Vampire: x1.0, +0.1 per enhanced card scored ---

    def test_vampire_gains_on_enhanced(self) -> None:
        h = _handler("Vampire")
        card = _c(Rank.ACE, S, enhancement=Enhancement.BONUS)
        h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert h.joker.internal_value == pytest.approx(1.1)
        assert card.enhancement == Enhancement.NONE

    def test_vampire_no_gain_on_plain(self) -> None:
        h = _handler("Vampire")
        card = _c(Rank.ACE, S)
        h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert h.joker.internal_value == pytest.approx(1.0)


# ===========================================================================
# CATEGORY 3: Multiplicative Jokers (at least 2 tested)
# ===========================================================================


class TestMultiplicativeJokers:
    """Verify xMult Jokers apply multipliers correctly."""

    # --- Blackboard ---

    def test_blackboard_all_spades_clubs(self) -> None:
        state = _state(hand=[
            _c(Rank.ACE, S), _c(Rank.KING, C), _c(Rank.QUEEN, S),
        ])
        h = _handler("Blackboard", state)
        ev = evaluate_hand([_c(Rank.TWO, D)])
        c, m = h.independent(ev, 0.0, 2.0)
        assert m == 6.0  # 2 * 3

    def test_blackboard_mixed_suits(self) -> None:
        state = _state(hand=[
            _c(Rank.ACE, S), _c(Rank.KING, D),
        ])
        h = _handler("Blackboard", state)
        ev = evaluate_hand([_c(Rank.TWO, H)])
        c, m = h.independent(ev, 0.0, 2.0)
        assert m == 2.0  # no trigger

    def test_blackboard_empty_hand(self) -> None:
        state = _state(hand=[])
        h = _handler("Blackboard", state)
        ev = evaluate_hand([_c(Rank.TWO, H)])
        c, m = h.independent(ev, 0.0, 2.0)
        assert m == 2.0  # no held cards → no trigger

    # --- The Duo ---

    def test_the_duo_pair(self) -> None:
        h = _handler("The Duo")
        c, m = h.independent(_eval_pair(), 0.0, 3.0)
        assert m == 6.0  # 3 * 2

    def test_the_duo_no_pair(self) -> None:
        h = _handler("The Duo")
        c, m = h.independent(_eval_high(), 0.0, 3.0)
        assert m == 3.0

    # --- The Trio ---

    def test_the_trio_three(self) -> None:
        h = _handler("The Trio")
        c, m = h.independent(_eval_three(), 0.0, 2.0)
        assert m == 6.0

    # --- The Family ---

    def test_the_family_four_of_a_kind(self) -> None:
        h = _handler("The Family")
        ev = evaluate_hand([
            _c(Rank.NINE, S), _c(Rank.NINE, H),
            _c(Rank.NINE, C), _c(Rank.NINE, D),
        ])
        c, m = h.independent(ev, 0.0, 2.0)
        assert m == 8.0  # 2 * 4

    # --- The Order ---

    def test_the_order_straight(self) -> None:
        h = _handler("The Order")
        c, m = h.independent(_eval_straight(), 0.0, 2.0)
        assert m == 6.0

    # --- The Tribe ---

    def test_the_tribe_flush(self) -> None:
        h = _handler("The Tribe")
        c, m = h.independent(_eval_flush(), 0.0, 3.0)
        assert m == 6.0

    # --- Steel Joker ---

    def test_steel_joker_counts_steel(self) -> None:
        cards = [
            _c(Rank.ACE, S, enhancement=Enhancement.STEEL),
            _c(Rank.KING, H, enhancement=Enhancement.STEEL),
            _c(Rank.TWO, C),
        ]
        state = _state(full_deck=cards)
        h = _handler("Steel Joker", state)
        c, m = h.independent(_eval_high(), 0.0, 2.0)
        assert m == pytest.approx(2.8)  # 2 * (1 + 0.2*2) = 2 * 1.4

    def test_steel_joker_no_steel(self) -> None:
        state = _state(full_deck=[_c(Rank.ACE, S)])
        h = _handler("Steel Joker", state)
        c, m = h.independent(_eval_high(), 0.0, 2.0)
        assert m == pytest.approx(2.0)  # x1

    # --- Stone Joker ---

    def test_stone_joker_counts_stone(self) -> None:
        cards = [
            _c(Rank.ACE, S, enhancement=Enhancement.STONE),
            _c(Rank.KING, H, enhancement=Enhancement.STONE),
            _c(Rank.TWO, C, enhancement=Enhancement.STONE),
        ]
        state = _state(full_deck=cards)
        h = _handler("Stone Joker", state)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 75.0  # 3 * 25

    # --- Joker Stencil ---

    def test_joker_stencil_empty_slots(self) -> None:
        jc1 = _joker_card("Joker Stencil")
        state = _state(jokers=[jc1], max_joker_slots=5)
        handler = create_joker_handler(jc1, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 2.0)
        assert m == 8.0  # x4 (5 - 1 = 4 empty)

    def test_joker_stencil_full(self) -> None:
        jcs = [_joker_card(f"J{i}") for i in range(5)]
        jcs[0].name = "Joker Stencil"
        state = _state(jokers=jcs, max_joker_slots=5)
        handler = create_joker_handler(jcs[0], state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 2.0)
        assert m == 2.0  # x1 (0 empty → max(1, 0) = 1)

    # --- Seeing Double ---

    def test_seeing_double_club_and_other(self) -> None:
        h = _handler("Seeing Double")
        ev = evaluate_hand([_c(Rank.ACE, C), _c(Rank.ACE, S)])
        c, m = h.independent(ev, 0.0, 2.0)
        assert m == 4.0

    def test_seeing_double_only_clubs(self) -> None:
        h = _handler("Seeing Double")
        ev = evaluate_hand([_c(Rank.ACE, C), _c(Rank.ACE, C)])
        c, m = h.independent(ev, 0.0, 2.0)
        assert m == 2.0  # no other suit

    # --- Flower Pot ---

    def test_flower_pot_all_suits(self) -> None:
        h = _handler("Flower Pot")
        ev = evaluate_hand([
            _c(Rank.ACE, S), _c(Rank.ACE, H),
            _c(Rank.ACE, C), _c(Rank.ACE, D),
        ])
        c, m = h.independent(ev, 0.0, 2.0)
        assert m == 6.0  # 4oK, all 4 suits score

    def test_flower_pot_wild_fills_missing(self) -> None:
        h = _handler("Flower Pot")
        ev = evaluate_hand([
            _c(Rank.ACE, S), _c(Rank.ACE, H),
            _c(Rank.ACE, D, enhancement=Enhancement.WILD),
        ])
        c, m = h.independent(ev, 0.0, 2.0)
        assert m == 6.0  # 3oK all score; Wild covers Clubs

    # --- Card Sharp ---

    def test_card_sharp_repeat_hand(self) -> None:
        h = _handler("Card Sharp")
        h.on_played(_eval_pair(), 0.0, 0.0)
        h.on_played(_eval_pair(), 0.0, 0.0)
        c, m = h.independent(_eval_pair(), 0.0, 2.0)
        assert m == 6.0

    def test_card_sharp_different_hand(self) -> None:
        h = _handler("Card Sharp")
        h.on_played(_eval_pair(), 0.0, 0.0)
        h.on_played(_eval_high(), 0.0, 0.0)
        c, m = h.independent(_eval_high(), 0.0, 2.0)
        assert m == 2.0

    def test_card_sharp_resets_on_round_end(self) -> None:
        h = _handler("Card Sharp")
        h.on_played(_eval_pair(), 0.0, 0.0)
        h.on_round_end()
        h.on_played(_eval_pair(), 0.0, 0.0)
        c, m = h.independent(_eval_pair(), 0.0, 2.0)
        assert m == 2.0  # reset → first time this round

    # --- Driver's License ---

    def test_drivers_license_enough_enhanced(self) -> None:
        cards = [
            _c(Rank(r), S, enhancement=Enhancement.BONUS)
            for r in range(2, 15)
        ] + [
            _c(Rank(r), H, enhancement=Enhancement.MULT)
            for r in range(2, 6)
        ]
        state = _state(full_deck=cards)
        h = _handler("Driver's License", state)
        c, m = h.independent(_eval_high(), 0.0, 2.0)
        assert m == 6.0  # 17 enhanced → x3

    def test_drivers_license_not_enough(self) -> None:
        cards = [_c(Rank.ACE, S, enhancement=Enhancement.BONUS)]
        state = _state(full_deck=cards)
        h = _handler("Driver's License", state)
        c, m = h.independent(_eval_high(), 0.0, 2.0)
        assert m == 2.0


# ===========================================================================
# CATEGORY 4: Per-Card Jokers — Suit Jokers with Wild card tests
# ===========================================================================


class TestSuitJokersWithWild:
    """All four suit Jokers match their suit AND Wild cards."""

    # --- Greedy (Diamond) ---

    def test_greedy_diamond(self) -> None:
        h = _handler("Greedy Joker")
        card = _c(Rank.ACE, D)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 3.0

    def test_greedy_non_diamond(self) -> None:
        h = _handler("Greedy Joker")
        card = _c(Rank.ACE, S)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 0.0

    def test_greedy_wild(self) -> None:
        h = _handler("Greedy Joker")
        card = _c(Rank.ACE, S, enhancement=Enhancement.WILD)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 3.0

    # --- Lusty (Heart) ---

    def test_lusty_heart(self) -> None:
        h = _handler("Lusty Joker")
        card = _c(Rank.ACE, H)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 3.0

    def test_lusty_non_heart(self) -> None:
        h = _handler("Lusty Joker")
        card = _c(Rank.ACE, C)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 0.0

    def test_lusty_wild(self) -> None:
        h = _handler("Lusty Joker")
        card = _c(Rank.ACE, C, enhancement=Enhancement.WILD)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 3.0

    # --- Wrathful (Spade) ---

    def test_wrathful_spade(self) -> None:
        h = _handler("Wrathful Joker")
        card = _c(Rank.ACE, S)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 3.0

    def test_wrathful_non_spade(self) -> None:
        h = _handler("Wrathful Joker")
        card = _c(Rank.ACE, D)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 0.0

    def test_wrathful_wild(self) -> None:
        h = _handler("Wrathful Joker")
        card = _c(Rank.ACE, H, enhancement=Enhancement.WILD)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 3.0

    # --- Gluttonous (Club) ---

    def test_gluttonous_club(self) -> None:
        h = _handler("Gluttonous Joker")
        card = _c(Rank.ACE, C)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 3.0

    def test_gluttonous_non_club(self) -> None:
        h = _handler("Gluttonous Joker")
        card = _c(Rank.ACE, H)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 0.0

    def test_gluttonous_wild(self) -> None:
        h = _handler("Gluttonous Joker")
        card = _c(Rank.ACE, H, enhancement=Enhancement.WILD)
        c, m = h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert m == 3.0


# ===========================================================================
# CATEGORY 4: Per-Card Jokers — additional tests
# ===========================================================================


class TestPerCardJokers:
    """Test additional per-card Jokers."""

    # --- Fibonacci ---

    def test_fibonacci_ace(self) -> None:
        h = _handler("Fibonacci")
        c, m = h.on_scored(_c(Rank.ACE, S), _eval_high(), 0.0, 0.0)
        assert m == 8.0

    def test_fibonacci_two(self) -> None:
        h = _handler("Fibonacci")
        c, m = h.on_scored(_c(Rank.TWO, S), _eval_high(), 0.0, 0.0)
        assert m == 8.0

    def test_fibonacci_eight(self) -> None:
        h = _handler("Fibonacci")
        c, m = h.on_scored(_c(Rank.EIGHT, S), _eval_high(), 0.0, 0.0)
        assert m == 8.0

    def test_fibonacci_non_fib(self) -> None:
        h = _handler("Fibonacci")
        c, m = h.on_scored(_c(Rank.KING, S), _eval_high(), 0.0, 0.0)
        assert m == 0.0

    # --- Scary Face ---

    def test_scary_face_king(self) -> None:
        h = _handler("Scary Face")
        c, m = h.on_scored(_c(Rank.KING, S), _eval_high(), 0.0, 0.0)
        assert c == 30.0

    def test_scary_face_non_face(self) -> None:
        h = _handler("Scary Face")
        c, m = h.on_scored(_c(Rank.TWO, S), _eval_high(), 0.0, 0.0)
        assert c == 0.0

    # --- Scholar ---

    def test_scholar_ace(self) -> None:
        h = _handler("Scholar")
        c, m = h.on_scored(_c(Rank.ACE, S), _eval_high(), 0.0, 0.0)
        assert c == 20.0
        assert m == 4.0

    def test_scholar_non_ace(self) -> None:
        h = _handler("Scholar")
        c, m = h.on_scored(_c(Rank.KING, S), _eval_high(), 0.0, 0.0)
        assert c == 0.0 and m == 0.0

    # --- Even Steven ---

    def test_even_steven_ten(self) -> None:
        h = _handler("Even Steven")
        c, m = h.on_scored(_c(Rank.TEN, S), _eval_high(), 0.0, 0.0)
        assert m == 4.0

    def test_even_steven_jack(self) -> None:
        h = _handler("Even Steven")
        c, m = h.on_scored(_c(Rank.JACK, S), _eval_high(), 0.0, 0.0)
        assert m == 0.0  # J is not even

    # --- Odd Todd ---

    def test_odd_todd_ace(self) -> None:
        h = _handler("Odd Todd")
        c, m = h.on_scored(_c(Rank.ACE, S), _eval_high(), 0.0, 0.0)
        assert c == 31.0

    def test_odd_todd_king(self) -> None:
        h = _handler("Odd Todd")
        c, m = h.on_scored(_c(Rank.KING, S), _eval_high(), 0.0, 0.0)
        assert c == 0.0  # K is not odd

    # --- Smiley Face ---

    def test_smiley_face_queen(self) -> None:
        h = _handler("Smiley Face")
        c, m = h.on_scored(_c(Rank.QUEEN, S), _eval_high(), 0.0, 0.0)
        assert m == 5.0

    # --- Photograph ---

    def test_photograph_first_face(self) -> None:
        h = _handler("Photograph")
        h.on_played(_eval_pair(), 0.0, 0.0)
        c, m = h.on_scored(_c(Rank.KING, S), _eval_high(), 0.0, 2.0)
        assert m == 4.0  # 2 * 2

    def test_photograph_second_face(self) -> None:
        h = _handler("Photograph")
        h.on_played(_eval_pair(), 0.0, 0.0)
        h.on_scored(_c(Rank.KING, S), _eval_high(), 0.0, 2.0)
        c, m = h.on_scored(_c(Rank.QUEEN, S), _eval_high(), 0.0, 2.0)
        assert m == 2.0  # only first face gets x2

    def test_photograph_non_face(self) -> None:
        h = _handler("Photograph")
        h.on_played(_eval_pair(), 0.0, 0.0)
        c, m = h.on_scored(_c(Rank.TWO, S), _eval_high(), 0.0, 2.0)
        assert m == 2.0

    def test_photograph_resets_each_hand(self) -> None:
        h = _handler("Photograph")
        h.on_played(_eval_pair(), 0.0, 0.0)
        h.on_scored(_c(Rank.KING, S), _eval_high(), 0.0, 2.0)
        h.on_played(_eval_pair(), 0.0, 0.0)
        c, m = h.on_scored(_c(Rank.QUEEN, S), _eval_high(), 0.0, 2.0)
        assert m == 4.0  # first face of NEW hand → x2 again

    # --- Baron ---

    def test_baron_king_held(self) -> None:
        h = _handler("Baron")
        c, m = h.on_held(_c(Rank.KING, S), _eval_high(), 0.0, 2.0)
        assert m == 3.0  # 2 * 1.5

    def test_baron_non_king(self) -> None:
        h = _handler("Baron")
        c, m = h.on_held(_c(Rank.QUEEN, S), _eval_high(), 0.0, 2.0)
        assert m == 2.0

    # --- Raised Fist ---

    def test_raised_fist_lowest_card(self) -> None:
        cards = [_c(Rank.TWO, S), _c(Rank.KING, H), _c(Rank.ACE, C)]
        state = _state(hand=cards)
        h = _handler("Raised Fist", state)
        ev = evaluate_hand([_c(Rank.FIVE, D)])
        c, m = h.on_held(cards[0], ev, 0.0, 0.0)  # 2 is lowest
        assert m == 4.0  # 2 * 2 chip value

    def test_raised_fist_not_lowest(self) -> None:
        cards = [_c(Rank.TWO, S), _c(Rank.KING, H)]
        state = _state(hand=cards)
        h = _handler("Raised Fist", state)
        ev = evaluate_hand([_c(Rank.FIVE, D)])
        c, m = h.on_held(cards[1], ev, 0.0, 0.0)
        assert m == 0.0

    # --- Triboulet ---

    def test_triboulet_king(self) -> None:
        h = _handler("Triboulet")
        c, m = h.on_scored(_c(Rank.KING, S), _eval_high(), 0.0, 2.0)
        assert m == 4.0

    def test_triboulet_queen(self) -> None:
        h = _handler("Triboulet")
        c, m = h.on_scored(_c(Rank.QUEEN, S), _eval_high(), 0.0, 2.0)
        assert m == 4.0

    def test_triboulet_non_royal(self) -> None:
        h = _handler("Triboulet")
        c, m = h.on_scored(_c(Rank.JACK, S), _eval_high(), 0.0, 2.0)
        assert m == 2.0

    # --- Arrowhead ---

    def test_arrowhead_spade(self) -> None:
        h = _handler("Arrowhead")
        c, m = h.on_scored(_c(Rank.ACE, S), _eval_high(), 0.0, 0.0)
        assert c == 50.0

    def test_arrowhead_wild(self) -> None:
        h = _handler("Arrowhead")
        c, m = h.on_scored(
            _c(Rank.ACE, H, enhancement=Enhancement.WILD),
            _eval_high(), 0.0, 0.0,
        )
        assert c == 50.0

    # --- Onyx Agate ---

    def test_onyx_agate_club(self) -> None:
        h = _handler("Onyx Agate")
        c, m = h.on_scored(_c(Rank.ACE, C), _eval_high(), 0.0, 0.0)
        assert m == 7.0

    def test_onyx_agate_wild(self) -> None:
        h = _handler("Onyx Agate")
        c, m = h.on_scored(
            _c(Rank.ACE, D, enhancement=Enhancement.WILD),
            _eval_high(), 0.0, 0.0,
        )
        assert m == 7.0

    # --- Walkie Talkie ---

    def test_walkie_talkie_ten(self) -> None:
        h = _handler("Walkie Talkie")
        c, m = h.on_scored(_c(Rank.TEN, S), _eval_high(), 0.0, 0.0)
        assert c == 10.0
        assert m == 4.0

    def test_walkie_talkie_four(self) -> None:
        h = _handler("Walkie Talkie")
        c, m = h.on_scored(_c(Rank.FOUR, S), _eval_high(), 0.0, 0.0)
        assert c == 10.0
        assert m == 4.0

    def test_walkie_talkie_other(self) -> None:
        h = _handler("Walkie Talkie")
        c, m = h.on_scored(_c(Rank.ACE, S), _eval_high(), 0.0, 0.0)
        assert c == 0.0 and m == 0.0

    # --- Shoot the Moon ---

    def test_shoot_the_moon_queen(self) -> None:
        h = _handler("Shoot the Moon")
        c, m = h.on_held(_c(Rank.QUEEN, S), _eval_high(), 0.0, 0.0)
        assert m == 13.0

    def test_shoot_the_moon_non_queen(self) -> None:
        h = _handler("Shoot the Moon")
        c, m = h.on_held(_c(Rank.KING, S), _eval_high(), 0.0, 0.0)
        assert m == 0.0

    # --- Hiker ---

    def test_hiker_permanently_adds_chips(self) -> None:
        h = _handler("Hiker")
        card = _c(Rank.TWO, S)
        original = card.base_chips
        h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert card.base_chips == original + 5
        h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert card.base_chips == original + 10


# ===========================================================================
# CATEGORY 5: Economy Jokers
# ===========================================================================


class TestEconomyJokers:
    """Verify economy Jokers generate/modify money correctly."""

    def test_golden_joker_round_end(self) -> None:
        state = _state(money=10)
        h = _handler("Golden Joker", state)
        h.on_round_end()
        assert state.money == 14

    def test_delayed_gratification_with_discards(self) -> None:
        state = _state(money=0, discards_remaining=3)
        h = _handler("Delayed Gratification", state)
        h.on_round_end()
        assert state.money == 6  # 2 * 3

    def test_delayed_gratification_no_discards(self) -> None:
        state = _state(money=0, discards_remaining=0)
        h = _handler("Delayed Gratification", state)
        h.on_round_end()
        assert state.money == 0

    def test_to_the_moon(self) -> None:
        state = _state(money=23)
        h = _handler("To the Moon", state)
        h.on_round_end()
        assert state.money == 27  # 23 + (23 // 5) = 23 + 4

    def test_bull_chips_per_dollar(self) -> None:
        state = _state(money=15)
        h = _handler("Bull", state)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert c == 30.0  # 2 * 15

    def test_bootstraps_mult_per_5(self) -> None:
        state = _state(money=17)
        h = _handler("Bootstraps", state)
        c, m = h.independent(_eval_high(), 0.0, 0.0)
        assert m == 6.0  # 2 * (17 // 5) = 2 * 3

    def test_egg_gains_sell_value(self) -> None:
        jc = _joker_card("Egg")
        jc.sell_value = 3
        state = _state()
        handler = create_joker_handler(jc, state, EventBus())
        handler.on_round_end()
        assert jc.sell_value == 6

    def test_rocket_earns_at_round_end(self) -> None:
        state = _state(money=0)
        h = _handler("Rocket", state)
        h.on_round_end()
        assert state.money == 1

    def test_cloud9_counts_nines(self) -> None:
        deck = [
            _c(Rank.NINE, S), _c(Rank.NINE, H),
            _c(Rank.ACE, C), _c(Rank.NINE, D),
        ]
        state = _state(money=0, full_deck=deck)
        h = _handler("Cloud 9", state)
        h.on_round_end()
        assert state.money == 3

    def test_faceless_joker_3_face_cards(self) -> None:
        state = _state(money=0)
        h = _handler("Faceless Joker", state)
        cards = [_c(Rank.KING, S), _c(Rank.QUEEN, H), _c(Rank.JACK, C)]
        h.on_discard(cards)
        assert state.money == 5

    def test_faceless_joker_2_face_cards(self) -> None:
        state = _state(money=0)
        h = _handler("Faceless Joker", state)
        cards = [_c(Rank.KING, S), _c(Rank.QUEEN, H)]
        h.on_discard(cards)
        assert state.money == 0

    def test_gift_card_increases_sell_values(self) -> None:
        jc1 = _joker_card("Gift Card")
        jc1.sell_value = 2
        jc2 = _joker_card("Other")
        jc2.sell_value = 3
        state = _state(jokers=[jc1, jc2])
        handler = create_joker_handler(jc1, state, EventBus())
        handler.on_round_end()
        assert jc1.sell_value == 3
        assert jc2.sell_value == 4

    def test_baseball_card_uncommon_mult(self) -> None:
        jc_base = _joker_card("Baseball Card")
        jc_unc1 = _joker_card("Other1")
        jc_unc1.rarity = JokerRarity.UNCOMMON
        jc_unc2 = _joker_card("Other2")
        jc_unc2.rarity = JokerRarity.UNCOMMON
        state = _state(jokers=[jc_base, jc_unc1, jc_unc2])
        handler = create_joker_handler(jc_base, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 2.0)
        assert m == pytest.approx(4.5)  # 2 * 1.5 * 1.5


# ===========================================================================
# CATEGORY 6: Retrigger Jokers
# ===========================================================================


class TestRetriggerJokers:
    """Verify retrigger Jokers return correct counts."""

    # --- Mime: retrigger held cards ---

    def test_mime_retriggers_held(self) -> None:
        h = _handler("Mime")
        card = _c(Rank.KING, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=False) == 1

    def test_mime_no_retrigger_played(self) -> None:
        h = _handler("Mime")
        card = _c(Rank.KING, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=True) == 0

    # --- Dusk: retrigger on final hand ---

    def test_dusk_final_hand(self) -> None:
        state = _state(hands_remaining=0)
        h = _handler("Dusk", state)
        card = _c(Rank.KING, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=True) == 1

    def test_dusk_not_final_hand(self) -> None:
        state = _state(hands_remaining=2)
        h = _handler("Dusk", state)
        card = _c(Rank.KING, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=True) == 0

    def test_dusk_no_retrigger_held(self) -> None:
        state = _state(hands_remaining=0)
        h = _handler("Dusk", state)
        card = _c(Rank.KING, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=False) == 0

    # --- Hack: retrigger 2, 3, 4, 5 ---

    def test_hack_rank_3(self) -> None:
        h = _handler("Hack")
        card = _c(Rank.THREE, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=True) == 1

    def test_hack_rank_6(self) -> None:
        h = _handler("Hack")
        card = _c(Rank.SIX, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=True) == 0

    def test_hack_all_valid_ranks(self) -> None:
        h = _handler("Hack")
        ev = _eval_high()
        for r in [Rank.TWO, Rank.THREE, Rank.FOUR, Rank.FIVE]:
            assert h.retrigger_count(_c(r, S), ev, is_played=True) == 1

    # --- Seltzer: retrigger for 10 hands ---

    def test_seltzer_retriggers_while_active(self) -> None:
        h = _handler("Seltzer")
        card = _c(Rank.ACE, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=True) == 1

    def test_seltzer_decrements(self) -> None:
        h = _handler("Seltzer")
        for _ in range(5):
            h.on_played(_eval_high(), 0.0, 0.0)
        assert h.joker.internal_value == 5

    # --- Hanging Chad: retrigger first scoring card 2 extra times ---

    def test_hanging_chad_first_card(self) -> None:
        h = _handler("Hanging Chad")
        ev = _eval_pair()
        first_card = ev.scoring_cards[0]
        assert h.retrigger_count(first_card, ev, is_played=True) == 2

    def test_hanging_chad_second_card(self) -> None:
        h = _handler("Hanging Chad")
        ev = _eval_pair()
        if len(ev.scoring_cards) > 1:
            second = ev.scoring_cards[1]
            assert h.retrigger_count(second, ev, is_played=True) == 0

    # --- Sock and Buskin: retrigger face cards ---

    def test_sock_buskin_face_card(self) -> None:
        h = _handler("Sock and Buskin")
        card = _c(Rank.KING, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=True) == 1

    def test_sock_buskin_non_face(self) -> None:
        h = _handler("Sock and Buskin")
        card = _c(Rank.TWO, S)
        ev = _eval_high()
        assert h.retrigger_count(card, ev, is_played=True) == 0

    # --- Integration: scoring.py _count_retriggers uses handlers ---

    def test_scoring_retrigger_with_hack(self) -> None:
        from balatro.engine.scoring import ScoringEngine
        hack_jc = _joker_card("Hack")
        state = _state(jokers=[hack_jc])
        engine = ScoringEngine(state, EventBus())
        card3 = _c(Rank.THREE, S)
        ev = _eval_high()
        count = engine._count_retriggers(card3, ev, is_played=True)
        assert count == 1  # Hack retriggers rank 3

    def test_scoring_retrigger_with_red_seal_and_hack(self) -> None:
        from balatro.engine.scoring import ScoringEngine
        hack_jc = _joker_card("Hack")
        state = _state(jokers=[hack_jc])
        engine = ScoringEngine(state, EventBus())
        card = _c(Rank.FOUR, S, seal=Seal.RED)
        ev = _eval_high()
        count = engine._count_retriggers(card, ev, is_played=True)
        assert count == 2  # Red Seal + Hack

    def test_scoring_retrigger_no_joker(self) -> None:
        from balatro.engine.scoring import ScoringEngine
        state = _state()
        engine = ScoringEngine(state, EventBus())
        card = _c(Rank.THREE, S)
        ev = _eval_high()
        count = engine._count_retriggers(card, ev, is_played=True)
        assert count == 0


# ===========================================================================
# CATEGORY 6: Meta Jokers — basic checks
# ===========================================================================


class TestMetaJokers:
    """Verify meta Jokers with gameplay-altering effects."""

    def test_burglar_adds_hands_removes_discards(self) -> None:
        state = _state(hands_remaining=4, discards_remaining=3)
        h = _handler("Burglar", state)
        h.on_blind_select()
        assert state.hands_remaining == 7
        assert state.discards_remaining == 0

    def test_midas_mask_sets_gold(self) -> None:
        h = _handler("Midas Mask")
        card = _c(Rank.KING, S)
        h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert card.enhancement == Enhancement.GOLD

    def test_midas_mask_ignores_non_face(self) -> None:
        h = _handler("Midas Mask")
        card = _c(Rank.TWO, S)
        h.on_scored(card, _eval_high(), 0.0, 0.0)
        assert card.enhancement == Enhancement.NONE

    def test_turtle_bean_initial_value(self) -> None:
        h = _handler("Turtle Bean")
        assert h.joker.internal_value == 5

    def test_turtle_bean_decreases(self) -> None:
        h = _handler("Turtle Bean")
        h.on_round_end()
        assert h.joker.internal_value == 4

    def test_riff_raff_creates_jokers(self) -> None:
        state = _state(jokers=[], max_joker_slots=5)
        h = _handler("Riff-Raff", state)
        h.on_blind_select()
        assert len(state.jokers) == 2


# ===========================================================================
# CATEGORY 7: Blueprint and Brainstorm
# ===========================================================================


class TestBlueprintAndBrainstorm:
    """Verify Blueprint/Brainstorm copy and recursive resolution."""

    def test_blueprint_copies_flat_joker(self) -> None:
        """Blueprint to the left of base Joker (+4 Mult) should add +4 Mult."""
        bp = _joker_card("Blueprint")
        base = _joker_card("Joker")
        state = _state(jokers=[bp, base])
        handler = create_joker_handler(bp, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 0.0)
        assert m == 4.0

    def test_blueprint_copies_multiplicative_joker(self) -> None:
        """Blueprint copies Blackboard (x3 Mult when all held are Spades/Clubs)."""
        bp = _joker_card("Blueprint")
        bb = _joker_card("Blackboard")
        held = [_c(Rank.TWO, S), _c(Rank.THREE, C)]
        state = _state(jokers=[bp, bb], hand=held)
        handler = create_joker_handler(bp, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 2.0)
        assert m == 6.0  # 2 * 3

    def test_blueprint_copies_per_card_joker(self) -> None:
        """Blueprint copies Greedy Joker (+3 Mult on Diamond scored)."""
        bp = _joker_card("Blueprint")
        greedy = _joker_card("Greedy Joker")
        state = _state(jokers=[bp, greedy])
        handler = create_joker_handler(bp, state, EventBus())
        c, m = handler.on_scored(_c(Rank.ACE, D), _eval_high(), 0.0, 0.0)
        assert m == 3.0

    def test_blueprint_rightmost_does_nothing(self) -> None:
        """Blueprint as rightmost Joker has nothing to copy."""
        bp = _joker_card("Blueprint")
        state = _state(jokers=[bp])
        handler = create_joker_handler(bp, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 5.0)
        assert m == 5.0  # unchanged

    def test_blueprint_chain_resolves(self) -> None:
        """Blueprint → Blueprint → real Joker resolves to the real Joker."""
        bp1 = _joker_card("Blueprint")
        bp2 = _joker_card("Blueprint")
        base = _joker_card("Joker")
        state = _state(jokers=[bp1, bp2, base])
        handler = create_joker_handler(bp1, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 0.0)
        assert m == 4.0

    def test_blueprint_chain_nothing_after(self) -> None:
        """Blueprint → Blueprint with nothing after does nothing (no crash)."""
        bp1 = _joker_card("Blueprint")
        bp2 = _joker_card("Blueprint")
        state = _state(jokers=[bp1, bp2])
        handler = create_joker_handler(bp1, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 5.0)
        assert m == 5.0

    def test_brainstorm_copies_leftmost(self) -> None:
        """Brainstorm copies jokers[0] (base Joker → +4 Mult)."""
        base = _joker_card("Joker")
        bs = _joker_card("Brainstorm")
        state = _state(jokers=[base, bs])
        handler = create_joker_handler(bs, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 0.0)
        assert m == 4.0

    def test_brainstorm_as_leftmost_does_nothing(self) -> None:
        """Brainstorm as leftmost copies itself → does nothing."""
        bs = _joker_card("Brainstorm")
        state = _state(jokers=[bs])
        handler = create_joker_handler(bs, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 5.0)
        assert m == 5.0

    def test_blueprint_copies_retrigger_joker(self) -> None:
        """Blueprint copies Mime → adds retrigger for held cards."""
        bp = _joker_card("Blueprint")
        mime = _joker_card("Mime")
        state = _state(jokers=[bp, mime])
        handler = create_joker_handler(bp, state, EventBus())
        card = _c(Rank.KING, S)
        ev = _eval_high()
        assert handler.retrigger_count(card, ev, is_played=False) == 1
        assert handler.retrigger_count(card, ev, is_played=True) == 0

    def test_brainstorm_copies_blueprint_chain(self) -> None:
        """Brainstorm → Blueprint(leftmost) → real Joker resolves correctly."""
        bp = _joker_card("Blueprint")
        base = _joker_card("Joker")
        bs = _joker_card("Brainstorm")
        state = _state(jokers=[bp, base, bs])
        handler = create_joker_handler(bs, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 0.0)
        assert m == 4.0  # Brainstorm → Blueprint → Joker (+4)

    def test_no_infinite_loop_blueprint_brainstorm_cycle(self) -> None:
        """Blueprint → Brainstorm → Blueprint cycle terminates safely."""
        bp = _joker_card("Blueprint")
        bs = _joker_card("Brainstorm")
        state = _state(jokers=[bp, bs])
        handler = create_joker_handler(bp, state, EventBus())
        c, m = handler.independent(_eval_high(), 0.0, 5.0)
        assert m == 5.0  # cannot resolve, does nothing


# ===========================================================================
# joker_data.json validation
# ===========================================================================

import json
from pathlib import Path

_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "joker_data.json"
_REQUIRED_FIELDS = {
    "id", "name", "description", "rarity", "cost",
    "activation", "effect_type", "effect_value", "condition", "scaling",
}
_VALID_RARITIES = {"common", "uncommon", "rare", "legendary"}
_VALID_EFFECT_TYPES = {
    "flat_mult", "flat_chips", "x_mult", "chips_and_mult",
    "economy", "effect", "retrigger",
}


# ===========================================================================
# Parameterized base class tests (Remediation Item 6)
# ===========================================================================


class TestParameterizedBaseClasses:
    """Verify parameterized base classes produce correct behaviour."""

    def test_suit_mult_joker_triggers_on_matching_suit(self) -> None:
        h = _handler("Greedy Joker")
        card = _c(Rank.ACE, D)
        _, mult = h.on_scored(card, _eval_high(), 0, 0)
        assert mult == 3

    def test_suit_mult_joker_ignores_wrong_suit(self) -> None:
        h = _handler("Greedy Joker")
        card = _c(Rank.ACE, S)
        _, mult = h.on_scored(card, _eval_high(), 0, 0)
        assert mult == 0

    def test_suit_mult_joker_wild_matches(self) -> None:
        h = _handler("Lusty Joker")
        card = _c(Rank.ACE, S, enhancement=Enhancement.WILD)
        _, mult = h.on_scored(card, _eval_high(), 0, 0)
        assert mult == 3

    def test_suit_chip_joker_triggers(self) -> None:
        h = _handler("Arrowhead")
        card = _c(Rank.ACE, S)
        chips, _ = h.on_scored(card, _eval_high(), 0, 0)
        assert chips == 50

    def test_suit_chip_joker_ignores_wrong_suit(self) -> None:
        h = _handler("Arrowhead")
        card = _c(Rank.ACE, H)
        chips, _ = h.on_scored(card, _eval_high(), 0, 0)
        assert chips == 0

    def test_hand_type_mult_joker_triggers(self) -> None:
        h = _handler("Jolly Joker")
        pair_ev = evaluate_hand([
            _c(Rank.ACE, S), _c(Rank.ACE, H),
        ])
        _, mult = h.independent(pair_ev, 0, 0)
        assert mult == 8

    def test_hand_type_mult_joker_no_match(self) -> None:
        h = _handler("Jolly Joker")
        _, mult = h.independent(_eval_high(), 0, 0)
        assert mult == 0

    def test_hand_type_chip_joker_triggers(self) -> None:
        h = _handler("Sly Joker")
        pair_ev = evaluate_hand([
            _c(Rank.ACE, S), _c(Rank.ACE, H),
        ])
        chips, _ = h.independent(pair_ev, 0, 0)
        assert chips == 50

    def test_hand_type_xmult_joker_triggers(self) -> None:
        h = _handler("The Duo")
        pair_ev = evaluate_hand([
            _c(Rank.ACE, S), _c(Rank.ACE, H),
        ])
        _, mult = h.independent(pair_ev, 0, 4)
        assert mult == 8  # 4 * 2

    def test_hand_type_xmult_joker_no_match(self) -> None:
        h = _handler("The Duo")
        _, mult = h.independent(_eval_high(), 0, 4)
        assert mult == 4

    def test_all_suit_mult_jokers_are_instances(self) -> None:
        for name in [
            "Greedy Joker", "Lusty Joker",
            "Wrathful Joker", "Gluttonous Joker", "Onyx Agate",
        ]:
            h = _handler(name)
            assert isinstance(h, SuitMultJoker), (
                f"{name} should be SuitMultJoker"
            )

    def test_all_hand_type_mult_jokers_are_instances(self) -> None:
        for name in [
            "Jolly Joker", "Zany Joker", "Mad Joker",
            "Crazy Joker", "Droll Joker",
        ]:
            h = _handler(name)
            assert isinstance(h, HandTypeMultJoker), (
                f"{name} should be HandTypeMultJoker"
            )

    def test_all_hand_type_chip_jokers_are_instances(self) -> None:
        for name in [
            "Sly Joker", "Wily Joker", "Clever Joker",
            "Devious Joker", "Crafty Joker",
        ]:
            h = _handler(name)
            assert isinstance(h, HandTypeChipJoker), (
                f"{name} should be HandTypeChipJoker"
            )

    def test_all_hand_type_xmult_jokers_are_instances(self) -> None:
        for name in [
            "The Duo", "The Trio", "The Family",
            "The Order", "The Tribe",
        ]:
            h = _handler(name)
            assert isinstance(h, HandTypeXMultJoker), (
                f"{name} should be HandTypeXMultJoker"
            )

    def test_onyx_agate_bonus_value(self) -> None:
        """Onyx Agate should give +7 mult (not +3 like Gluttonous)."""
        h = _handler("Onyx Agate")
        card = _c(Rank.ACE, C)
        _, mult = h.on_scored(card, _eval_high(), 0, 0)
        assert mult == 7

    def test_parameterized_classes_inherit_joker_handler(self) -> None:
        for name in [
            "Greedy Joker", "Arrowhead", "Jolly Joker",
            "Sly Joker", "The Duo",
        ]:
            h = _handler(name)
            assert isinstance(h, JokerHandler)


# ===========================================================================
# Circular dependency resolution tests (Remediation Item 9)
# ===========================================================================


class TestNoCircularDependency:
    """Verify the joker registry is co-located with JokerHandler."""

    def test_registry_lives_in_jokers_module(self) -> None:
        """JOKER_HANDLERS must be defined in jokers.py, not joker_registry.py."""
        from balatro.engine import jokers
        assert hasattr(jokers, "JOKER_HANDLERS")
        assert hasattr(jokers, "register_joker")
        assert hasattr(jokers, "create_joker_handler")

    def test_facade_reexports_same_objects(self) -> None:
        """joker_registry.py must re-export the same dict and functions."""
        from balatro.engine import joker_registry, jokers
        assert joker_registry.JOKER_HANDLERS is jokers.JOKER_HANDLERS
        assert joker_registry.register_joker is jokers.register_joker
        assert joker_registry.create_joker_handler is jokers.create_joker_handler

    def test_no_delayed_import_in_jokers_module(self) -> None:
        """jokers.py must not contain delayed imports from joker_registry."""
        import inspect
        from balatro.engine import jokers
        source = inspect.getsource(jokers)
        assert "from balatro.engine.joker_registry import" not in source

    def test_create_handler_returns_correct_type(self) -> None:
        """create_joker_handler in jokers.py produces working handlers."""
        from balatro.engine.jokers import create_joker_handler
        state = _state()
        bus = EventBus()
        jc = _joker_card(name="Joker")
        handler = create_joker_handler(jc, state, bus)
        assert isinstance(handler, JokerHandler)
        _, mult = handler.independent(_eval_high(), 0, 0)
        assert mult == 4

    def test_create_handler_fallback_for_unknown(self) -> None:
        from balatro.engine.jokers import create_joker_handler
        state = _state()
        bus = EventBus()
        jc = _joker_card(name="NonexistentJoker999")
        handler = create_joker_handler(jc, state, bus)
        assert isinstance(handler, JokerHandler)
        _, mult = handler.independent(_eval_high(), 0, 0)
        assert mult == 0


class TestJokerDataJson:
    """Validate data/joker_data.json against the spec and handler registry."""

    @classmethod
    def _load(cls) -> list[dict[str, object]]:
        with open(_DATA_PATH, encoding="utf-8") as f:
            return json.load(f)

    def test_file_exists(self) -> None:
        assert _DATA_PATH.exists(), f"joker_data.json not found at {_DATA_PATH}"

    def test_exactly_150_entries(self) -> None:
        data = self._load()
        assert len(data) == 150

    def test_unique_ids(self) -> None:
        data = self._load()
        ids = [entry["id"] for entry in data]
        assert len(ids) == len(set(ids)), "Duplicate ids found"

    def test_unique_names(self) -> None:
        data = self._load()
        names = [entry["name"] for entry in data]
        assert len(names) == len(set(names)), "Duplicate names found"

    def test_all_required_fields_present(self) -> None:
        data = self._load()
        for entry in data:
            missing = _REQUIRED_FIELDS - set(entry.keys())
            assert not missing, f"Entry {entry.get('name', '?')} missing: {missing}"

    def test_valid_rarities(self) -> None:
        data = self._load()
        for entry in data:
            assert entry["rarity"] in _VALID_RARITIES, (
                f"{entry['name']}: invalid rarity '{entry['rarity']}'"
            )

    def test_valid_effect_types(self) -> None:
        data = self._load()
        for entry in data:
            assert entry["effect_type"] in _VALID_EFFECT_TYPES, (
                f"{entry['name']}: invalid effect_type '{entry['effect_type']}'"
            )

    def test_every_json_name_has_handler(self) -> None:
        data = self._load()
        json_names = {entry["name"] for entry in data}
        handler_names = set(JOKER_HANDLERS.keys())
        missing = json_names - handler_names
        assert not missing, f"JSON names without handlers: {missing}"

    def test_every_handler_has_json_entry(self) -> None:
        data = self._load()
        json_names = {entry["name"] for entry in data}
        handler_names = set(JOKER_HANDLERS.keys())
        extra = handler_names - json_names
        assert not extra, f"Handlers without JSON entries: {extra}"

    def test_ids_are_sequential(self) -> None:
        data = self._load()
        ids = sorted(entry["id"] for entry in data)
        assert ids == list(range(1, 151))

    def test_costs_are_positive_integers(self) -> None:
        data = self._load()
        for entry in data:
            assert isinstance(entry["cost"], int), (
                f"{entry['name']}: cost must be int"
            )
            assert entry["cost"] > 0, f"{entry['name']}: cost must be positive"

    def test_scaling_is_boolean(self) -> None:
        data = self._load()
        for entry in data:
            assert isinstance(entry["scaling"], bool), (
                f"{entry['name']}: scaling must be bool"
            )
